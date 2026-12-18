param(
    [ValidateSet('cpu', 'cuda')]
    [string]$Profile = 'cpu',

    [ValidateSet('all', 'semantic-core', 'compute-core', 'model-stack', 'vector-store')]
    [string]$Component = 'all',

    [ValidateSet('official', 'mirror')]
    [string]$Source = 'official',

    [string]$WaitForProcessName = '',

    [switch]$ApplyPendingOnly,

    [string]$DiagnosticsPath = '',

    [string]$ResultPath = ''
)

$ErrorActionPreference = 'Stop'

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if ((Test-Path (Join-Path $scriptDir 'launcher.exe')) -or (Test-Path (Join-Path $scriptDir 'Caelune.exe')) -or (Test-Path (Join-Path $scriptDir 'OmniClipRAG.exe'))) {
    $appDir = $scriptDir
} else {
    $appDir = (Resolve-Path (Join-Path $scriptDir '..')).ProviderPath
}

function Get-DefaultDataRoot {
    $roamingRoot = [string]($env:APPDATA)
    if ([string]::IsNullOrWhiteSpace($roamingRoot)) {
        $roamingRoot = [Environment]::GetFolderPath('ApplicationData')
    }
    $currentBootstrap = Join-Path (Join-Path $roamingRoot 'Caelune') 'bootstrap.json'
    $legacyBootstrap = Join-Path (Join-Path $roamingRoot 'OmniClip RAG') 'bootstrap.json'
    foreach ($bootstrapPath in @($currentBootstrap, $legacyBootstrap)) {
        if (-not (Test-Path -LiteralPath $bootstrapPath)) {
            continue
        }
        try {
            $bootstrapPayload = Get-Content -LiteralPath $bootstrapPath -Raw -Encoding UTF8 | ConvertFrom-Json
            $activeRoot = [string]($bootstrapPayload.active_data_root)
            if (-not [string]::IsNullOrWhiteSpace($activeRoot)) {
                return $activeRoot
            }
        } catch {
        }
    }
    $legacyRoot = Join-Path $roamingRoot 'OmniClip RAG'
    if (Test-Path -LiteralPath (Join-Path $legacyRoot 'config.json')) {
        return $legacyRoot
    }
    return (Join-Path $roamingRoot 'Caelune-default')
}

function Get-PreferredRuntimeRoot {
    $override = [string]($env:CAELUNE_RUNTIME_ROOT)
    if ([string]::IsNullOrWhiteSpace($override)) {
        $override = [string]($env:OMNICLIP_RUNTIME_ROOT)
    }
    if (-not [string]::IsNullOrWhiteSpace($override)) {
        $resolvedOverride = Resolve-Path -LiteralPath $override -ErrorAction SilentlyContinue
        if ($null -ne $resolvedOverride) {
            return $resolvedOverride.ProviderPath
        }
        return $override
    }
    $defaultRoot = Get-DefaultDataRoot
    $configPath = Join-Path $defaultRoot 'config.json'
    $dataRoot = $defaultRoot
    if (Test-Path $configPath) {
        try {
            $configPayload = Get-Content -LiteralPath $configPath -Raw -Encoding UTF8 | ConvertFrom-Json
            $configuredRoot = [string]($configPayload.data_root)
            if (-not [string]::IsNullOrWhiteSpace($configuredRoot)) {
                $dataRoot = $configuredRoot
            }
        } catch {
        }
    }
    return (Join-Path (Join-Path $dataRoot 'shared') 'runtime')
}

$target = Get-PreferredRuntimeRoot
$pendingRoot = Join-Path $target '.pending'
$pendingComponentRoot = Join-Path $pendingRoot $Component
$componentsRoot = Join-Path $target 'components'
$installVersion = (Get-Date).ToString('yyyyMMddHHmmssfff')
$componentRegistryPath = Join-Path $target '_runtime_components.json'
New-Item -ItemType Directory -Force -Path $target, $pendingRoot, $componentsRoot | Out-Null

function Normalize-ComponentId {
    param([string]$ComponentName)
    $normalized = ([string]($ComponentName) + '').Trim().ToLowerInvariant()
    switch ($normalized) {
        'compute-core' { return 'semantic-core' }
        'model-stack' { return 'semantic-core' }
        'gpu-acceleration' { return 'semantic-core' }
        default { return $(if ($normalized) { $normalized } else { 'all' }) }
    }
}

$normalizedRequestedComponent = Normalize-ComponentId $Component
$payloadTarget = Join-Path $componentsRoot ("{0}-{1}" -f $normalizedRequestedComponent, $installVersion)

function Get-RunningAppCount {
    param([string]$ProcessName)
    if ([string]::IsNullOrWhiteSpace($ProcessName)) {
        return 0
    }
    return @(
        Get-Process -Name $ProcessName -ErrorAction SilentlyContinue |
            Where-Object { $_.Id -ne $PID }
    ).Count
}

function Remove-RuntimeEntry {
    param([string]$EntryPath)
    if (-not (Test-Path $EntryPath)) {
        return
    }
    $item = Get-Item -LiteralPath $EntryPath -Force -ErrorAction SilentlyContinue
    if ($null -eq $item) {
        return
    }
    if ($item.PSIsContainer) {
        Remove-Item -LiteralPath $EntryPath -Recurse -Force -ErrorAction Stop
    } else {
        Remove-Item -LiteralPath $EntryPath -Force -ErrorAction Stop
    }
}

function Merge-RuntimeTree {
    param([string]$SourceRoot, [string]$TargetRoot)
    if (-not (Test-Path $SourceRoot)) {
        return
    }
    New-Item -ItemType Directory -Force -Path $TargetRoot | Out-Null
    foreach ($entry in @(Get-ChildItem -LiteralPath $SourceRoot -Force -ErrorAction SilentlyContinue)) {
        if ($entry.Name -in @('.pending', 'components')) {
            continue
        }
        $targetPath = Join-Path $TargetRoot $entry.Name
        if (Test-Path $targetPath) {
            Remove-RuntimeEntry -EntryPath $targetPath
        }
        Move-Item -LiteralPath $entry.FullName -Destination $targetPath -Force
    }
}

function Remove-ItemIfEmpty {
    param([string]$PathValue)
    if (-not (Test-Path $PathValue)) {
        return
    }
    try {
        if (-not (Get-ChildItem -LiteralPath $PathValue -Force -ErrorAction SilentlyContinue)) {
            Remove-Item -LiteralPath $PathValue -Force -ErrorAction SilentlyContinue
        }
    } catch {
    }
}

function Get-LiveRuntimeComponentRoot {
    param([string]$RuntimeDir, [string]$ComponentName)
    $localComponentsRoot = Join-Path $RuntimeDir 'components'
    return (Join-Path $localComponentsRoot $ComponentName)
}

function Normalize-LegacyComponentRoots {
    param([string]$RuntimeDir)
    $localComponentsRoot = Join-Path $RuntimeDir 'components'
    if (-not (Test-Path $localComponentsRoot)) {
        return @()
    }
    $normalized = New-Object System.Collections.Generic.List[string]
    $componentDirs = @(Get-ChildItem -LiteralPath $localComponentsRoot -Directory -ErrorAction SilentlyContinue | Sort-Object Name)
    foreach ($componentDir in $componentDirs) {
        $componentName = Normalize-ComponentId $componentDir.Name
        $targetRoot = Get-LiveRuntimeComponentRoot -RuntimeDir $RuntimeDir -ComponentName $componentName
        if ($componentDir.FullName -eq $targetRoot) {
            $normalized.Add($componentName)
            continue
        }
        if (Test-Path $targetRoot) {
            Merge-RuntimeTree -SourceRoot $componentDir.FullName -TargetRoot $targetRoot
            Remove-Item -LiteralPath $componentDir.FullName -Recurse -Force -ErrorAction SilentlyContinue
        } else {
            Move-Item -LiteralPath $componentDir.FullName -Destination $targetRoot -Force
        }
        $normalized.Add($componentName)
    }
    return @($normalized | Select-Object -Unique)
}

function Apply-PendingRuntimeUpdates {
    param([string]$RuntimeDir)

    $applied = New-Object System.Collections.Generic.List[string]
    foreach ($merged in @(Normalize-LegacyComponentRoots -RuntimeDir $RuntimeDir)) {
        $applied.Add($merged)
    }

    $localPendingRoot = Join-Path $RuntimeDir '.pending'
    if (-not (Test-Path $localPendingRoot)) {
        return @($applied)
    }

    $localComponentsRoot = Join-Path $RuntimeDir 'components'
    New-Item -ItemType Directory -Force -Path $localComponentsRoot | Out-Null
    $componentDirs = @(Get-ChildItem -LiteralPath $localPendingRoot -Directory -ErrorAction SilentlyContinue | Sort-Object Name)
    foreach ($componentDir in $componentDirs) {
        $localManifestPath = Join-Path $componentDir.FullName 'manifest.json'
        $localPayloadDir = Join-Path $componentDir.FullName 'payload'
        if (-not (Test-Path $localManifestPath) -or -not (Test-Path $localPayloadDir)) {
            continue
        }
        $manifest = Get-Content -LiteralPath $localManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $componentName = Normalize-ComponentId ([string]($manifest.component))
        if ([string]::IsNullOrWhiteSpace($componentName)) {
            $componentName = Normalize-ComponentId $componentDir.Name
        }
        $targetRoot = Get-LiveRuntimeComponentRoot -RuntimeDir $RuntimeDir -ComponentName $componentName
        if (Test-Path $targetRoot) {
            Remove-Item -LiteralPath $targetRoot -Recurse -Force -ErrorAction Stop
        }
        Move-Item -LiteralPath $localPayloadDir -Destination $targetRoot -Force
        $applied.Add($componentName)
        Remove-Item -LiteralPath $componentDir.FullName -Recurse -Force -ErrorAction SilentlyContinue
    }
    if (Test-Path $localPendingRoot) {
        Remove-ItemIfEmpty -PathValue $localPendingRoot
    }
    return @($applied | Select-Object -Unique)
}

function Start-PendingApplyHelper {
    param([string]$ProcessName)

    $pwsh = $null
    try {
        $pwsh = (Get-Command pwsh -ErrorAction Stop).Source
    } catch {
        $pwsh = (Get-Command powershell -ErrorAction Stop).Source
    }
    $args = @('-ExecutionPolicy', 'Bypass', '-NoProfile', '-File', $PSCommandPath, '-ApplyPendingOnly')
    if (-not [string]::IsNullOrWhiteSpace($ProcessName)) {
        $args += @('-WaitForProcessName', $ProcessName)
    }
    Start-Process -FilePath $pwsh -ArgumentList $args -WindowStyle Hidden | Out-Null
}

if ($ApplyPendingOnly) {
    $applyLockPath = Join-Path $pendingRoot '.apply.lock'
    $lockStream = $null
    try {
        try {
            $lockStream = [System.IO.File]::Open($applyLockPath, [System.IO.FileMode]::OpenOrCreate, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
        } catch {
            exit 0
        }
        $name = ''
        if ($null -ne $WaitForProcessName) {
            $name = $WaitForProcessName.Trim()
        }
        if ($name) {
            while ((Get-RunningAppCount -ProcessName $name) -gt 0) {
                Start-Sleep -Seconds 1
            }
        }
        $applied = @(Apply-PendingRuntimeUpdates -RuntimeDir $target)
        if ($applied.Count -gt 0) {
            Write-Host ("Applied pending runtime updates: " + ($applied -join ', '))
        }
        exit 0
    } finally {
        if ($null -ne $lockStream) {
            $lockStream.Dispose()
        }
        Remove-Item -LiteralPath $applyLockPath -Force -ErrorAction SilentlyContinue
    }
}

$runningApp = $false
$name = ''
if ($null -ne $WaitForProcessName) {
    $name = $WaitForProcessName.Trim()
}
if ($name) {
    $runningApp = (Get-RunningAppCount -ProcessName $name) -gt 0
    if ($runningApp) {
        Write-Host "Detected running process '$name'. Packages will be downloaded into a pending staging area and activated automatically after Caelune closes."
    }
}

$effectiveProfile = $Profile
$runtimeSupportDir = Join-Path $appDir 'runtime_support'
$driverPath = Join-Path $runtimeSupportDir 'install_runtime_driver.py'
$manifestPath = Join-Path (Join-Path (Join-Path $runtimeSupportDir 'manifests') $effectiveProfile) ($Component + '.json')
$bundledPythonExe = Join-Path $runtimeSupportDir 'python\tools\python.exe'
$pythonExe = $null
$pythonPrefix = @()
$usingBundledPython = Test-Path $bundledPythonExe
if ($usingBundledPython) {
    $pythonExe = $bundledPythonExe
} elseif (-not ((Test-Path (Join-Path $appDir 'launcher.exe')) -or (Test-Path (Join-Path $appDir 'Caelune.exe')) -or (Test-Path (Join-Path $appDir 'OmniClipRAG.exe')))) {
    try {
        $cmd = Get-Command py -ErrorAction Stop
        $pythonExe = $cmd.Source
        $pythonPrefix = @('-3.13')
    } catch {
        try {
            $cmd = Get-Command python -ErrorAction Stop
            $pythonExe = $cmd.Source
            $pythonPrefix = @()
        } catch {
        }
    }
}
if (-not $pythonExe) {
    throw "Bundled runtime Python is missing or incomplete. Re-download the packaged app, then run InstallRuntime.ps1 again."
}
if (-not (Test-Path $driverPath)) {
    throw "Runtime installer driver is missing: $driverPath"
}
if (-not (Test-Path $manifestPath)) {
    throw "Runtime manifest is missing: $manifestPath"
}

if (Test-Path $payloadTarget) {
    Remove-Item -LiteralPath $payloadTarget -Recurse -Force -ErrorAction SilentlyContinue
}
New-Item -ItemType Directory -Force -Path $payloadTarget | Out-Null

function Write-AtomicJsonFile {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][hashtable]$Payload
    )
    $parentDir = Split-Path -Parent $Path
    if ($parentDir) {
        New-Item -ItemType Directory -Force -Path $parentDir | Out-Null
    }
    $tmpPath = Join-Path $parentDir ('.' + [IO.Path]::GetFileName($Path) + '.' + $PID + '.tmp')
    $bakPath = $tmpPath + '.bak'
    $json = $Payload | ConvertTo-Json -Depth 6
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    try {
        [IO.File]::WriteAllText($tmpPath, $json, $utf8NoBom)
        $delays = @(20, 40, 80, 120, 200)
        for ($i = 0; $i -le $delays.Length; $i++) {
            try {
                if (Test-Path -LiteralPath $Path) {
                    [IO.File]::Replace($tmpPath, $Path, $bakPath)
                } else {
                    [IO.File]::Move($tmpPath, $Path)
                }
                return
            } catch {
                if ($i -ge $delays.Length) {
                    throw
                }
                Start-Sleep -Milliseconds $delays[$i]
            }
        }
    } finally {
        foreach ($cleanup in @($tmpPath, $bakPath)) {
            if (Test-Path -LiteralPath $cleanup) {
                Remove-Item -LiteralPath $cleanup -Force -ErrorAction SilentlyContinue
            }
        }
    }
}

$sharedRoot = Split-Path -Parent $target
$runtimeLogDir = Join-Path (Join-Path $sharedRoot 'logs') 'runtime'
$wheelhouseRoot = Join-Path (Join-Path (Join-Path $target '_downloads') $effectiveProfile) $Component
$requestStamp = (Get-Date).ToString('yyyyMMdd-HHmmssfff')
$diagnosticsPath = if ([string]::IsNullOrWhiteSpace($DiagnosticsPath)) { Join-Path $runtimeLogDir ("runtime-install-{0}.json" -f $requestStamp) } else { $DiagnosticsPath }
$resultPath = if ([string]::IsNullOrWhiteSpace($ResultPath)) { Join-Path $runtimeLogDir ("runtime-install-{0}.result.json" -f $requestStamp) } else { $ResultPath }
New-Item -ItemType Directory -Force -Path $runtimeLogDir, $wheelhouseRoot | Out-Null
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $diagnosticsPath), (Split-Path -Parent $resultPath) | Out-Null

$registryCommitted = $false
try {
    Write-Host "Installing Caelune runtime profile '$effectiveProfile' / component '$Component' / source '$Source' into isolated component root: $payloadTarget"
    if ($usingBundledPython) {
        Write-Host "Using bundled Python runtime installer: $pythonExe"
    } else {
        Write-Host "Using developer fallback Python interpreter: $pythonExe"
    }
    Write-Host "Runtime wheelhouse: $wheelhouseRoot"
    Write-Host "Runtime diagnostics: $diagnosticsPath"

    & $pythonExe @pythonPrefix $driverPath --manifest $manifestPath --profile $effectiveProfile --component $Component --source $Source --runtime-root $target --payload-target $payloadTarget --wheelhouse $wheelhouseRoot --diagnostics-path $diagnosticsPath --result-path $resultPath
    if ($LASTEXITCODE -ne 0) {
        $failureDetail = ''
        if (Test-Path $resultPath) {
            try {
                $failurePayload = Get-Content -LiteralPath $resultPath -Raw -Encoding UTF8 | ConvertFrom-Json
                $failureDetail = [string]($failurePayload.error_message)
            } catch {
            }
        }
        try {
            if (Test-Path $payloadTarget) {
                Remove-Item -LiteralPath $payloadTarget -Recurse -Force -ErrorAction SilentlyContinue
            }
        } catch {
        }
        if ([string]::IsNullOrWhiteSpace($failureDetail)) {
            throw "Runtime installation failed. Diagnostic log: $diagnosticsPath"
        }
        throw "Runtime installation failed. $failureDetail Diagnostic log: $diagnosticsPath"
    }

    $resultPayload = Get-Content -LiteralPath $resultPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $cleanupPatterns = @($resultPayload.cleanup_patterns | Where-Object { -not [string]::IsNullOrWhiteSpace([string]$_) })
    $requiredModules = @($resultPayload.required_modules | Where-Object { -not [string]::IsNullOrWhiteSpace([string]$_) })
    $effectiveSource = [string]($resultPayload.selected_source)
    if ([string]::IsNullOrWhiteSpace($effectiveSource)) {
        $effectiveSource = $Source
    }

    $registryTempPath = Join-Path $payloadTarget '_registry_tmp.json'
    @"
import json
import os
import sys
import time
from pathlib import Path

registry_path = Path(sys.argv[1]).resolve()
component_names = [name.strip() for name in sys.argv[2].split(',') if name.strip()]
runtime_root = Path(sys.argv[3]).resolve()
payload_target_path = Path(sys.argv[4]).resolve()
profile_name = sys.argv[5].strip()
source_name = sys.argv[6].strip()
created_at = sys.argv[7].strip()
result_path = Path(sys.argv[8]).resolve() if len(sys.argv) > 8 and sys.argv[8].strip() else None


def atomic_write_json(path: Path, payload: dict, *, ensure_ascii: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        tmp_path.write_text(json.dumps(payload, ensure_ascii=ensure_ascii, indent=2), encoding='utf-8')
        delays = (0.02, 0.04, 0.08, 0.12, 0.20)
        for attempt in range(len(delays) + 1):
            try:
                os.replace(tmp_path, path)
                return
            except OSError:
                if attempt >= len(delays):
                    raise
                time.sleep(delays[attempt])
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


if result_path is None or not result_path.exists():
    raise RuntimeError('Upstream driver result file is missing.')

try:
    result_data = json.loads(result_path.read_text(encoding='utf-8'))
except Exception as exc:
    raise RuntimeError(f'Upstream driver result file is unreadable or invalid JSON: {exc}') from exc

if not isinstance(result_data, dict):
    raise RuntimeError('Upstream driver result payload must be a JSON object.')

if str(result_data.get('status') or '').strip().lower() != 'ok':
    upstream_err = str(result_data.get('error_message') or '').strip()
    raise RuntimeError(f"Upstream driver did not succeed (status={result_data.get('status')!r}): {upstream_err or 'no detail'}")

if result_data.get('driver_validated') is not True:
    raise RuntimeError('Upstream driver result is missing driver_validated=true.')

res_profile = str(result_data.get('profile') or '').strip().lower()
if not res_profile or res_profile != profile_name.lower():
    raise RuntimeError(f"Upstream driver profile mismatch: expected {profile_name!r}, got {res_profile!r}.")

component_aliases = {'compute-core': 'semantic-core', 'model-stack': 'semantic-core'}
raw_res_component = str(result_data.get('component') or '').strip().lower()
res_component = component_aliases.get(raw_res_component, raw_res_component)
expected_components = [name.lower() for name in component_names]
expected_driver_component = (
    'all' if (len(expected_components) > 1 or expected_components == ['all']) else expected_components[0]
)
if not res_component or res_component != expected_driver_component:
    raise RuntimeError(
        f"Upstream driver component mismatch: expected {expected_driver_component!r}, got {raw_res_component!r}."
    )

res_payload_target = str(result_data.get('payload_target') or '').strip()
if not res_payload_target:
    raise RuntimeError('Upstream driver result is missing payload_target.')
if Path(res_payload_target).resolve() != payload_target_path:
    raise RuntimeError(
        f"Upstream driver payload_target mismatch: expected {str(payload_target_path)!r}, got {res_payload_target!r}."
    )

torch_version = str(result_data.get('torch_version') or '').strip()
torch_cuda_build = str(result_data.get('torch_cuda_build') or '').strip()
manifest_sha256 = str(result_data.get('manifest_sha256') or '').strip()

registry = {}
if registry_path.exists():
    try:
        payload = json.loads(registry_path.read_text(encoding='utf-8'))
    except Exception as exc:
        raise RuntimeError(
            f'Existing runtime component registry is unreadable or corrupted ({registry_path}): {exc}'
        ) from exc
    if not isinstance(payload, dict) or not all(isinstance(v, dict) for v in payload.values()):
        raise RuntimeError(
            f'Existing runtime component registry has an invalid structure ({registry_path}); refusing to overwrite.'
        )
    registry = payload

if 'all' in registry and 'all' not in component_names:
    registry.pop('all', None)
try:
    payload_target = str(payload_target_path.relative_to(runtime_root))
except Exception:
    payload_target = str(payload_target_path)
for component_name in component_names:
    entry = {
        'path': payload_target,
        'profile': profile_name,
        'source': source_name,
        'created_at': created_at,
        'validated': True,
    }
    if torch_version:
        entry['torch_version'] = torch_version
    if torch_cuda_build:
        entry['torch_cuda_build'] = torch_cuda_build
    if manifest_sha256:
        entry['manifest_sha256'] = manifest_sha256
    registry[component_name] = entry

atomic_write_json(registry_path, registry, ensure_ascii=True)

try:
    final_result = dict(result_data)
    final_result['status'] = 'ok'
    final_result['driver_validated'] = True
    final_result['registration_completed'] = True
    final_result['registered_at'] = created_at
    final_result['registry_path'] = str(registry_path)
    atomic_write_json(result_path, final_result, ensure_ascii=False)
except Exception as exc:
    print(
        f'Runtime component was registered in {registry_path}, but updating final result notification failed: {exc}',
        file=sys.stderr,
        flush=True,
    )
    sys.exit(2)
"@ | & $pythonExe @pythonPrefix -I - $componentRegistryPath $(if ($normalizedRequestedComponent -eq 'all') { 'semantic-core,vector-store' } else { $normalizedRequestedComponent }) $target $payloadTarget $effectiveProfile $effectiveSource (Get-Date).ToString('o') $resultPath
    $regExitCode = $LASTEXITCODE
    if ($regExitCode -eq 2) {
        $registryCommitted = $true
        Write-Warning "Runtime component was registered in $componentRegistryPath, but updating final result notification ($resultPath) failed. Do not reinstall; refresh runtime status or restart Caelune."
        exit 2
    }
    if ($regExitCode -ne 0) { throw "Runtime registry update failed." }

    $registryCommitted = $true
    Write-Host "Runtime validation succeeded."
    Write-Host "Runtime component was installed successfully."
    Write-Host "Runtime diagnostic log: $diagnosticsPath"
    if ($runningApp) {
        Write-Host "Restart Caelune.exe after the download finishes. The new runtime component has been registered and the next launch will use it automatically."
    } else {
        Write-Host "Runtime component is ready to use immediately."
    }
} catch {
    if ($registryCommitted) {
        Write-Warning "Runtime component was already registered in $componentRegistryPath, but a post-registration step failed: $($_.Exception.Message)"
        exit 2
    }
    $errMsg = $_.Exception.Message
    try {
        $existingStatus = ''
        $existingErr = ''
        if (Test-Path -LiteralPath $resultPath) {
            try {
                $existing = Get-Content -LiteralPath $resultPath -Raw -Encoding UTF8 | ConvertFrom-Json
                $existingStatus = [string]($existing.status)
                $existingErr = [string]($existing.error_message)
            } catch {
            }
        }
        $finalErr = if ($existingStatus -eq 'error' -and -not [string]::IsNullOrWhiteSpace($existingErr)) { $existingErr } else { $errMsg }
        Write-AtomicJsonFile -Path $resultPath -Payload @{
            status = 'error'
            registration_completed = $false
            error_type = $_.Exception.GetType().Name
            error_message = $finalErr
            diagnostics_path = $diagnosticsPath
        }
    } catch {
    }
    throw
}
