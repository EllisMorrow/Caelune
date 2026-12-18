from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch
import unittest

from omniclip_rag.runtime_support import bundled_python_executable, load_runtime_manifest
from omniclip_rag.vector_index import detect_acceleration, inspect_runtime_environment, runtime_component_status

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "install_runtime.ps1"
TEST_ROOT = ROOT / '.tmp' / 'test_runtime_install_script'


def _runtime_root_patches(app_root: Path):
    runtime_dir = app_root / 'runtime'
    return patch.multiple(
        'omniclip_rag.vector_index',
        _application_root_dir=lambda: app_root,
        _preferred_runtime_dir_path=lambda: runtime_dir,
    )


class RuntimeInstallScriptTests(unittest.TestCase):
    def tearDown(self) -> None:
        if TEST_ROOT.exists():
            shutil.rmtree(TEST_ROOT, ignore_errors=True)

    def test_runtime_install_script_uses_file_based_required_module_validation(self) -> None:
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("install_runtime_driver.py", text)
        self.assertIn("Bundled runtime Python is missing or incomplete.", text)
        self.assertIn("Using bundled Python runtime installer", text)
        self.assertIn("--diagnostics-path", text)
        self.assertIn("--wheelhouse", text)
        self.assertIn("[string]$DiagnosticsPath", text)
        self.assertIn("[string]$ResultPath", text)

    def test_runtime_install_script_reports_diagnostics_path_on_failure(self) -> None:
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertIn('Runtime installation failed. Diagnostic log:', text)
        self.assertIn('$diagnosticsPath', text)
        self.assertNotIn('Python 3.13+ was not found.', text)


    def test_runtime_install_script_keeps_semantic_core_profile_requested_by_caller(self) -> None:
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("$effectiveProfile = $Profile", text)
        self.assertNotIn("$effectiveProfile = if ($normalizedRequestedComponent -eq 'semantic-core') { 'cpu' } else { $Profile }", text)

    def test_runtime_support_manifest_loader_exposes_manifest_path_and_bundled_python_relative_path(self) -> None:
        manifest = load_runtime_manifest('cpu', 'semantic-core', app_dir=ROOT)
        self.assertEqual(manifest['profile'], 'cpu')
        self.assertEqual(manifest['component'], 'semantic-core')
        self.assertTrue(str(manifest['manifest_path']).endswith('runtime_support\\manifests\\cpu\\semantic-core.json'))
        bundled = bundled_python_executable(ROOT)
        self.assertTrue(str(bundled).endswith(str(Path('runtime_support') / 'python' / 'tools' / 'python.exe')))
        transformers = next(item for item in manifest['artifacts'] if item['name'] == 'transformers')
        self.assertEqual(transformers['version'], '4.57.6')
        self.assertEqual(manifest['repair']['inherit_component'], 'semantic-core')
        self.assertEqual([item['name'] for item in manifest['repair']['artifacts']], ['transformers'])

    def test_runtime_probe_ignores_installer_stdlib_entries_from_bootstrap_metadata(self) -> None:
        app_root = TEST_ROOT / 'bootstrap_ignore_stdlib' / 'app'
        runtime_dir = app_root / 'runtime'
        runtime_dir.mkdir(parents=True, exist_ok=True)
        (runtime_dir / '_runtime_bootstrap.json').write_text(json.dumps({
            'stdlib': r'C:\Python313\Lib',
            'platstdlib': r'C:\Python313\DLLs',
            'dll_dir': '',
        }), encoding='utf-8')

        def write_pkg(base: Path, name: str, body: str = '') -> None:
            package_dir = base / name
            package_dir.mkdir(parents=True, exist_ok=True)
            (package_dir / '__init__.py').write_text(body or '', encoding='utf-8')

        write_pkg(runtime_dir, 'torch', 'class cuda:\n    @staticmethod\n    def is_available():\n        return False\n\n__version__ = "2.10.0"\n')
        write_pkg(runtime_dir, 'sentence_transformers', 'from transformers.configuration_utils import PretrainedConfig\n')
        (runtime_dir / 'transformers' / 'utils').mkdir(parents=True, exist_ok=True)
        write_pkg(runtime_dir, 'transformers', '')
        (runtime_dir / 'transformers' / 'configuration_utils.py').write_text('class PretrainedConfig:\n    pass\n', encoding='utf-8')
        (runtime_dir / 'transformers' / 'utils' / '__init__.py').write_text('', encoding='utf-8')
        write_pkg(runtime_dir, 'huggingface_hub', '')
        (runtime_dir / 'huggingface_hub' / 'hf_api.py').write_text('', encoding='utf-8')
        write_pkg(runtime_dir, 'safetensors', '')
        (runtime_dir / 'numpy' / '_core').mkdir(parents=True, exist_ok=True)
        write_pkg(runtime_dir, 'numpy', '__version__ = "2.0.0"\n')
        (runtime_dir / 'scipy' / 'linalg').mkdir(parents=True, exist_ok=True)
        write_pkg(runtime_dir, 'scipy', '')
        for module_name in ['torch', 'sentence_transformers', 'transformers', 'huggingface_hub', 'safetensors', 'numpy', 'scipy']:
            sys.modules.pop(module_name, None)
        with _runtime_root_patches(app_root), \
             patch('omniclip_rag.vector_index._ACCELERATION_CACHE', None), \
             patch('omniclip_rag.vector_index._detect_nvidia_gpus', return_value=[]), \
             patch('omniclip_rag.vector_index._detect_nvcc_version', return_value=''):
            payload = detect_acceleration(force_refresh=True)
        self.assertTrue(payload['torch_available'])
        self.assertTrue(payload['sentence_transformers_available'])

    def test_runtime_install_script_supports_apply_pending_only_helper_flow(self) -> None:
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertIn('[switch]$ApplyPendingOnly', text)
        self.assertIn('function Apply-PendingRuntimeUpdates', text)
        self.assertIn('function Start-PendingApplyHelper', text)
        self.assertIn('-ApplyPendingOnly', text)
        self.assertIn('Restart Caelune.exe after the download finishes.', text)
        self.assertIn('The new runtime component has been registered and the next launch will use it automatically.', text)

    def test_runtime_status_detects_known_incompatible_transformers_version(self) -> None:
        app_root = TEST_ROOT / 'known_bad_transformers' / 'app'
        runtime_dir = app_root / 'runtime'
        semantic_root = runtime_dir / 'components' / 'semantic-core'
        for package_name in ('torch', 'sentence_transformers', 'transformers', 'huggingface_hub', 'safetensors'):
            (semantic_root / package_name).mkdir(parents=True, exist_ok=True)
            (semantic_root / package_name / '__init__.py').write_text('', encoding='utf-8')
        (semantic_root / 'transformers' / 'utils').mkdir(parents=True, exist_ok=True)
        (semantic_root / 'huggingface_hub' / 'hf_api.py').write_text('', encoding='utf-8')
        (semantic_root / 'numpy' / '_core').mkdir(parents=True, exist_ok=True)
        (semantic_root / 'numpy' / '__init__.py').write_text('', encoding='utf-8')
        (semantic_root / 'scipy' / 'linalg').mkdir(parents=True, exist_ok=True)
        (semantic_root / 'scipy' / '__init__.py').write_text('', encoding='utf-8')
        (semantic_root / '_runtime_bootstrap.json').write_text('{}', encoding='utf-8')
        (semantic_root / '_runtime_manifest.json').write_text(
            json.dumps(
                {
                    'requirements': [
                        {'name': 'transformers', 'version': '4.57.2'},
                        {'name': 'sentence-transformers', 'version': '5.1.2'},
                    ]
                }
            ),
            encoding='utf-8',
        )

        with _runtime_root_patches(app_root):
            state = runtime_component_status('semantic-core')

        self.assertTrue(state['ready'])
        self.assertFalse(state['compatible'])
        self.assertEqual(state['package_versions']['transformers'], '4.57.2')
        self.assertIn('4.57.6', state['compatibility_issues'][0])

    def test_pending_runtime_payload_stays_staged_until_restart(self) -> None:
        app_root = TEST_ROOT / 'pending_detect' / 'app'
        runtime_dir = app_root / 'runtime'
        pending_semantic = runtime_dir / '.pending' / 'semantic-core' / 'payload'
        pending_semantic.mkdir(parents=True, exist_ok=True)

        def write_pkg(base: Path, name: str, body: str = '') -> None:
            package_dir = base / name
            package_dir.mkdir(parents=True, exist_ok=True)
            (package_dir / '__init__.py').write_text(body or '', encoding='utf-8')

        write_pkg(pending_semantic, 'torch', 'class cuda:\n    @staticmethod\n    def is_available():\n        return False\n\n__version__ = "2.10.0"\n')
        write_pkg(pending_semantic, 'sentence_transformers', 'from transformers.configuration_utils import PretrainedConfig\n')
        (pending_semantic / 'transformers' / 'utils').mkdir(parents=True, exist_ok=True)
        write_pkg(pending_semantic, 'transformers', '')
        (pending_semantic / 'transformers' / 'configuration_utils.py').write_text('class PretrainedConfig:\n    pass\n', encoding='utf-8')
        (pending_semantic / 'transformers' / 'utils' / '__init__.py').write_text('', encoding='utf-8')
        write_pkg(pending_semantic, 'huggingface_hub', '')
        (pending_semantic / 'huggingface_hub' / 'hf_api.py').write_text('', encoding='utf-8')
        write_pkg(pending_semantic, 'safetensors', '')
        (pending_semantic / 'numpy' / '_core').mkdir(parents=True, exist_ok=True)
        write_pkg(pending_semantic, 'numpy', '__version__ = "2.0.0"\n')
        (pending_semantic / 'scipy' / 'linalg').mkdir(parents=True, exist_ok=True)
        write_pkg(pending_semantic, 'scipy', '')
        (pending_semantic / '_runtime_bootstrap.json').write_text(json.dumps({'dll_dir': ''}), encoding='utf-8')
        (pending_semantic.parent / 'manifest.json').write_text(json.dumps({
            'component': 'semantic-core',
            'payload_dir': str(pending_semantic),
            'cleanup_patterns': ['torch', 'sentence_transformers', 'transformers', 'huggingface_hub', 'safetensors', 'numpy', 'scipy', '_runtime_bootstrap.json'],
        }), encoding='utf-8')

        for module_name in ['torch', 'sentence_transformers', 'transformers', 'huggingface_hub', 'safetensors', 'numpy', 'scipy']:
            sys.modules.pop(module_name, None)
        with _runtime_root_patches(app_root), \
             patch('omniclip_rag.vector_index._ACCELERATION_CACHE', None), \
             patch('omniclip_rag.vector_index._detect_nvidia_gpus', return_value=[]), \
             patch('omniclip_rag.vector_index._detect_nvcc_version', return_value=''):
            runtime_state = inspect_runtime_environment()
            semantic_state = runtime_component_status('semantic-core')
            payload = detect_acceleration(force_refresh=True)
        self.assertTrue(runtime_state['runtime_pending'])
        self.assertEqual(runtime_state['runtime_pending_components'], ['semantic-core'])
        self.assertFalse(runtime_state['runtime_complete'])
        self.assertEqual(semantic_state['status'], 'pending')
        self.assertFalse(semantic_state['ready'])
        self.assertFalse(payload['sentence_transformers_available'])

    def test_apply_pending_only_promotes_fake_runtime_payload_without_downloading(self) -> None:
        app_root = TEST_ROOT / 'app'
        runtime_dir = app_root / 'runtime'
        pending_semantic = runtime_dir / '.pending' / 'semantic-core' / 'payload'
        pending_vector = runtime_dir / '.pending' / 'vector-store' / 'payload'
        pending_semantic.mkdir(parents=True, exist_ok=True)
        pending_vector.mkdir(parents=True, exist_ok=True)
        (app_root / 'Caelune.exe').write_text('', encoding='utf-8')
        shutil.copy2(SCRIPT, app_root / 'InstallRuntime.ps1')

        def write_pkg(base: Path, name: str, body: str = '') -> None:
            package_dir = base / name
            package_dir.mkdir(parents=True, exist_ok=True)
            (package_dir / '__init__.py').write_text(body or '', encoding='utf-8')

        write_pkg(pending_semantic, 'torch', 'class cuda:\n    @staticmethod\n    def is_available():\n        return False\n\n__version__ = "2.10.0"\n')
        write_pkg(pending_semantic, 'sentence_transformers', 'from transformers.configuration_utils import PretrainedConfig\n')
        (pending_semantic / 'transformers' / 'utils').mkdir(parents=True, exist_ok=True)
        write_pkg(pending_semantic, 'transformers', '')
        (pending_semantic / 'transformers' / 'configuration_utils.py').write_text('class PretrainedConfig:\n    pass\n', encoding='utf-8')
        (pending_semantic / 'transformers' / 'utils' / '__init__.py').write_text('', encoding='utf-8')
        write_pkg(pending_semantic, 'huggingface_hub', '')
        (pending_semantic / 'huggingface_hub' / 'hf_api.py').write_text('', encoding='utf-8')
        write_pkg(pending_semantic, 'safetensors', '')
        (pending_semantic / 'numpy' / '_core').mkdir(parents=True, exist_ok=True)
        write_pkg(pending_semantic, 'numpy', '__version__ = "2.0.0"\n')
        (pending_semantic / 'scipy' / 'linalg').mkdir(parents=True, exist_ok=True)
        write_pkg(pending_semantic, 'scipy', '')
        (pending_semantic / '_runtime_bootstrap.json').write_text(json.dumps({'dll_dir': ''}), encoding='utf-8')
        (pending_semantic.parent / 'manifest.json').write_text(json.dumps({
            'component': 'semantic-core',
            'payload_dir': str(pending_semantic),
            'cleanup_patterns': ['torch', 'sentence_transformers', 'transformers', 'huggingface_hub', 'safetensors', 'numpy', 'scipy', '_runtime_bootstrap.json'],
        }), encoding='utf-8')

        for name in ['lancedb', 'onnxruntime', 'pyarrow', 'pandas']:
            write_pkg(pending_vector, name, '')
        (pending_vector.parent / 'manifest.json').write_text(json.dumps({
            'component': 'vector-store',
            'payload_dir': str(pending_vector),
            'cleanup_patterns': ['lancedb', 'onnxruntime', 'pyarrow', 'pandas'],
        }), encoding='utf-8')

        result = subprocess.run(
            [
                'powershell',
                '-ExecutionPolicy', 'Bypass',
                '-NoProfile',
                '-File', str(app_root / 'InstallRuntime.ps1'),
                '-ApplyPendingOnly',
            ],
            cwd=str(app_root),
            env={**os.environ, 'OMNICLIP_RUNTIME_ROOT': str(runtime_dir)},
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, msg=result.stdout + '\n' + result.stderr)
        self.assertFalse((runtime_dir / '.pending').exists() and any((runtime_dir / '.pending').iterdir()))
        self.assertTrue((runtime_dir / 'components' / 'semantic-core' / 'sentence_transformers').exists())
        self.assertTrue((runtime_dir / 'components' / 'semantic-core' / 'transformers').exists())
        self.assertTrue((runtime_dir / 'components' / 'semantic-core' / 'huggingface_hub').exists())
        self.assertTrue((runtime_dir / 'components' / 'vector-store' / 'lancedb').exists())
        self.assertTrue((runtime_dir / 'components' / 'semantic-core' / '_runtime_bootstrap.json').exists())

        for module_name in ['torch', 'sentence_transformers', 'transformers', 'huggingface_hub', 'safetensors', 'lancedb', 'onnxruntime', 'pyarrow', 'pandas', 'numpy', 'scipy']:
            sys.modules.pop(module_name, None)
        with _runtime_root_patches(app_root), \
             patch('omniclip_rag.vector_index._ACCELERATION_CACHE', None), \
             patch('omniclip_rag.vector_index._detect_nvidia_gpus', return_value=[]), \
             patch('omniclip_rag.vector_index._detect_nvcc_version', return_value=''):
            runtime_state = inspect_runtime_environment()
            semantic_state = runtime_component_status('semantic-core')
            vector_state = runtime_component_status('vector-store')
            payload = detect_acceleration(force_refresh=True)
        self.assertTrue(runtime_state['runtime_complete'])
        self.assertEqual(runtime_state['runtime_pending_components'], [])
        self.assertEqual(semantic_state['status'], 'ready')
        self.assertEqual(vector_state['status'], 'ready')
        self.assertTrue(payload['torch_available'])
        self.assertTrue(payload['sentence_transformers_available'])


    def test_componentized_runtime_layout_sanitizes_legacy_semantic_root_without_downloading(self) -> None:
        from omniclip_rag.runtime_layout import ensure_runtime_layout

        app_root = TEST_ROOT / 'sanitize_runtime_root' / 'app'
        runtime_dir = app_root / 'runtime'
        semantic_root = runtime_dir / 'components' / 'semantic-core'
        semantic_root.mkdir(parents=True, exist_ok=True)
        (semantic_root / 'torch').mkdir(parents=True, exist_ok=True)
        (semantic_root / 'torch' / '__init__.py').write_text('__version__ = "2.10.0"\n', encoding='utf-8')
        (semantic_root / 'numpy' / '_core').mkdir(parents=True, exist_ok=True)
        (semantic_root / 'numpy' / '__init__.py').write_text('__version__ = "2.4.3"\n', encoding='utf-8')
        (semantic_root / 'scipy' / 'linalg').mkdir(parents=True, exist_ok=True)
        (semantic_root / 'scipy' / '__init__.py').write_text('', encoding='utf-8')
        (semantic_root / 'sentence_transformers').mkdir(parents=True, exist_ok=True)
        (semantic_root / 'sentence_transformers' / '__init__.py').write_text('', encoding='utf-8')
        (semantic_root / 'transformers' / 'utils').mkdir(parents=True, exist_ok=True)
        (semantic_root / 'transformers' / '__init__.py').write_text('', encoding='utf-8')
        (semantic_root / 'huggingface_hub').mkdir(parents=True, exist_ok=True)
        (semantic_root / 'huggingface_hub' / '__init__.py').write_text('', encoding='utf-8')
        (semantic_root / 'huggingface_hub' / 'hf_api.py').write_text('', encoding='utf-8')
        (semantic_root / 'safetensors').mkdir(parents=True, exist_ok=True)
        (semantic_root / 'safetensors' / '__init__.py').write_text('', encoding='utf-8')

        (runtime_dir / 'numpy').mkdir(parents=True, exist_ok=True)
        (runtime_dir / 'numpy-2.4.3.dist-info').mkdir(parents=True, exist_ok=True)
        (runtime_dir / 'torch').mkdir(parents=True, exist_ok=True)

        ensure_runtime_layout(runtime_dir)

        self.assertFalse((runtime_dir / 'numpy').exists())
        self.assertFalse((runtime_dir / 'numpy-2.4.3.dist-info').exists())
        self.assertFalse((runtime_dir / 'torch').exists())
        self.assertTrue((semantic_root / 'numpy' / '__init__.py').exists())

    def test_powershell_51_registry_update_preserves_cpu_fields_without_argument_shifting(self) -> None:
        ps_exe = shutil.which('powershell.exe')
        if not ps_exe:
            self.skipTest('Windows PowerShell 5.1 is not available on this platform')
        script_text = SCRIPT.read_text(encoding='utf-8')
        start_marker = '$registryTempPath = Join-Path $payloadTarget \'_registry_tmp.json\''
        end_marker = 'if ($regExitCode -ne 0) { throw "Runtime registry update failed." }'
        self.assertIn(start_marker, script_text)
        self.assertIn(end_marker, script_text)
        snippet = script_text[script_text.index(start_marker):script_text.index(end_marker) + len(end_marker)]

        runtime_dir = TEST_ROOT / 'ps51_registry' / 'runtime'
        payload_target = runtime_dir / 'components' / 'semantic-core-cpu'
        payload_target.mkdir(parents=True, exist_ok=True)
        registry_path = runtime_dir / '_runtime_components.json'
        result_path = TEST_ROOT / 'ps51_registry' / 'result.json'
        result_path.write_text(
            json.dumps(
                {
                    'status': 'ok',
                    'driver_validated': True,
                    'registration_completed': False,
                    'profile': 'cpu',
                    'component': 'semantic-core',
                    'selected_source': 'official',
                    'payload_target': str(payload_target),
                    'torch_version': '2.10.0+cpu',
                    'torch_cuda_build': '',
                    'manifest_sha256': 'deadbeef1234567890',
                }
            ),
            encoding='utf-8',
        )

        harness = (
            f"$pythonExe = '{sys.executable}'\n"
            "$pythonPrefix = @()\n"
            f"$componentRegistryPath = '{registry_path}'\n"
            "$normalizedRequestedComponent = 'semantic-core'\n"
            f"$target = '{runtime_dir}'\n"
            f"$payloadTarget = '{payload_target}'\n"
            "$effectiveProfile = 'cpu'\n"
            "$effectiveSource = 'official'\n"
            f"$resultPath = '{result_path}'\n"
            + snippet
        )
        harness_path = TEST_ROOT / 'ps51_registry' / 'run_registry_update.ps1'
        harness_path.write_text(harness, encoding='utf-8-sig')

        completed = subprocess.run(
            [ps_exe, '-ExecutionPolicy', 'Bypass', '-NoProfile', '-File', str(harness_path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(completed.returncode, 0, msg=completed.stdout + '\n' + completed.stderr)
        registry = json.loads(registry_path.read_text(encoding='utf-8'))
        entry = registry['semantic-core']
        self.assertEqual(entry['profile'], 'cpu')
        self.assertEqual(entry['torch_version'], '2.10.0+cpu')
        self.assertNotIn('torch_cuda_build', entry)
        self.assertEqual(entry['manifest_sha256'], 'deadbeef1234567890')


if __name__ == "__main__":
    unittest.main()
