from __future__ import annotations

import json
import hashlib
import shutil
import subprocess
import sys
import unittest
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / 'runtime_support' / 'install_runtime_driver.py'
TEST_ROOT = ROOT / '.tmp' / 'test_runtime_install_driver'


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _build_pure_python_wheel(
    repo_dir: Path,
    *,
    package_name: str,
    import_name: str,
    version: str,
    init_body: str | None = None,
    extra_files: dict[str, str] | None = None,
) -> Path:
    repo_dir.mkdir(parents=True, exist_ok=True)
    normalized_name = package_name.replace('-', '_')
    wheel_name = f'{normalized_name}-{version}-py3-none-any.whl'
    wheel_path = repo_dir / wheel_name
    dist_info = f'{normalized_name}-{version}.dist-info'
    resolved_init = init_body if init_body is not None else f"__version__ = '{version}'\nVALUE = 'ok'\n"
    metadata = (
        'Metadata-Version: 2.1\n'
        f'Name: {package_name}\n'
        f'Version: {version}\n'
        'Summary: test wheel\n'
    )
    wheel = (
        'Wheel-Version: 1.0\n'
        'Generator: unittest\n'
        'Root-Is-Purelib: true\n'
        'Tag: py3-none-any\n'
    )
    extra = dict(extra_files or {})
    record_entries = [
        f'{import_name}/__init__.py,,',
        *[f'{rel_path},,' for rel_path in sorted(extra)],
        f'{dist_info}/METADATA,,',
        f'{dist_info}/WHEEL,,',
        f'{dist_info}/top_level.txt,,',
        f'{dist_info}/RECORD,,',
    ]
    record = '\n'.join(record_entries)
    with zipfile.ZipFile(wheel_path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f'{import_name}/__init__.py', resolved_init)
        for rel_path, content in extra.items():
            archive.writestr(rel_path, content)
        archive.writestr(f'{dist_info}/METADATA', metadata)
        archive.writestr(f'{dist_info}/WHEEL', wheel)
        archive.writestr(f'{dist_info}/top_level.txt', f'{import_name}\n')
        archive.writestr(f'{dist_info}/RECORD', record)
    return wheel_path


def _build_fake_torch_wheel(repo_dir: Path, *, version: str, cuda_build: str | None) -> Path:
    cuda_literal = repr(cuda_build) if cuda_build else 'None'
    version_py = f"__version__ = {version!r}\ncuda = {cuda_literal}\n"
    init_py = (
        f"from . import version\n"
        f"__version__ = version.__version__\n"
    )
    return _build_pure_python_wheel(
        repo_dir,
        package_name='torch',
        import_name='torch',
        version=version,
        init_body=init_py,
        extra_files={'torch/version.py': version_py},
    )


class RuntimeInstallDriverTests(unittest.TestCase):
    def tearDown(self) -> None:
        if TEST_ROOT.exists():
            shutil.rmtree(TEST_ROOT, ignore_errors=True)

    def _run_driver(
        self,
        manifest_path: Path,
        *,
        source: str = 'official',
        profile: str = 'cpu',
        payload_name: str = 'semantic-core-test',
    ) -> tuple[subprocess.CompletedProcess[str], Path, Path, Path]:
        runtime_root = TEST_ROOT / 'runtime'
        payload_target = runtime_root / 'components' / payload_name
        wheelhouse = runtime_root / '_downloads' / profile / 'semantic-core'
        diagnostics_path = TEST_ROOT / 'logs' / 'runtime' / 'runtime-install.json'
        result_path = TEST_ROOT / 'logs' / 'runtime' / 'runtime-install.result.json'
        command = [
            sys.executable,
            str(DRIVER),
            '--manifest',
            str(manifest_path),
            '--profile',
            profile,
            '--component',
            'semantic-core',
            '--source',
            source,
            '--runtime-root',
            str(runtime_root),
            '--payload-target',
            str(payload_target),
            '--wheelhouse',
            str(wheelhouse),
            '--diagnostics-path',
            str(diagnostics_path),
            '--result-path',
            str(result_path),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=120)
        return completed, payload_target, diagnostics_path, result_path

    def test_driver_installs_runtime_from_local_find_links_manifest(self) -> None:
        local_repo = TEST_ROOT / 'repo'
        _build_pure_python_wheel(local_repo, package_name='demo-pkg', import_name='demo_pkg', version='1.0.0')
        manifest_path = TEST_ROOT / 'manifest.json'
        manifest_path.write_text(
            json.dumps(
                {
                    'schema_version': 2,
                    'profile': 'cpu',
                    'component': 'semantic-core',
                    'python_tag': 'cp313',
                    'platform_tag': 'win_amd64',
                    'requirements': [
                        {
                            'name': 'demo-pkg',
                            'version': '1.0.0',
                            'requirement': 'demo-pkg==1.0.0',
                            'source_key': 'local',
                        }
                    ],
                    'artifacts': [
                        {
                            'name': 'demo-pkg',
                            'version': '1.0.0',
                            'requirement': 'demo-pkg==1.0.0',
                            'filename': 'demo_pkg-1.0.0-py3-none-any.whl',
                            'sha256': _sha256(local_repo / 'demo_pkg-1.0.0-py3-none-any.whl'),
                            'source_key': 'local',
                        }
                    ],
                    'source_profiles': {
                        'official': {
                            'local': {
                                'find_links': [str(local_repo)],
                            }
                        },
                        'mirror': {
                            'local': {
                                'find_links': [str(local_repo)],
                            }
                        },
                    },
                    'cleanup_patterns': ['demo_pkg', 'demo_pkg-1.0.0.dist-info'],
                    'required_modules': ['demo_pkg'],
                    'validation_probes': ['demo_pkg'],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding='utf-8',
        )

        completed, payload_target, diagnostics_path, result_path = self._run_driver(manifest_path)
        self.assertEqual(completed.returncode, 0, msg=completed.stdout + '\n' + completed.stderr)
        self.assertTrue((payload_target / 'demo_pkg' / '__init__.py').exists())
        self.assertTrue((payload_target / '_runtime_bootstrap.json').exists())
        self.assertTrue((payload_target / '_runtime_validation.json').exists())
        self.assertTrue((payload_target / '_runtime_manifest.json').exists())
        diagnostics = json.loads(diagnostics_path.read_text(encoding='utf-8'))
        result = json.loads(result_path.read_text(encoding='utf-8'))
        self.assertEqual(diagnostics['status'], 'ok')
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['selected_source'], 'official')
        artifact_names = {item['filename'] for item in result['downloaded_artifacts']}
        self.assertIn('demo_pkg-1.0.0-py3-none-any.whl', artifact_names)
        self.assertIn('[下载 1/1]', completed.stdout)
        self.assertIn('Runtime component was installed successfully.', completed.stdout)
        self.assertNotIn('"status": "ok"', completed.stdout)

    def test_driver_falls_back_to_mirror_source_when_primary_source_is_empty(self) -> None:
        local_repo = TEST_ROOT / 'mirror_repo'
        empty_repo = TEST_ROOT / 'empty_repo'
        empty_repo.mkdir(parents=True, exist_ok=True)
        _build_pure_python_wheel(local_repo, package_name='mirror-demo', import_name='mirror_demo', version='1.0.0')
        manifest_path = TEST_ROOT / 'fallback_manifest.json'
        manifest_path.write_text(
            json.dumps(
                {
                    'schema_version': 2,
                    'profile': 'cpu',
                    'component': 'semantic-core',
                    'python_tag': 'cp313',
                    'platform_tag': 'win_amd64',
                    'requirements': [
                        {
                            'name': 'mirror-demo',
                            'version': '1.0.0',
                            'requirement': 'mirror-demo==1.0.0',
                            'source_key': 'local',
                        }
                    ],
                    'artifacts': [
                        {
                            'name': 'mirror-demo',
                            'version': '1.0.0',
                            'requirement': 'mirror-demo==1.0.0',
                            'filename': 'mirror_demo-1.0.0-py3-none-any.whl',
                            'sha256': _sha256(local_repo / 'mirror_demo-1.0.0-py3-none-any.whl'),
                            'source_key': 'local',
                        }
                    ],
                    'source_profiles': {
                        'official': {
                            'local': {
                                'find_links': [str(empty_repo)],
                            }
                        },
                        'mirror': {
                            'local': {
                                'find_links': [str(local_repo)],
                            }
                        },
                    },
                    'cleanup_patterns': ['mirror_demo', 'mirror_demo-1.0.0.dist-info'],
                    'required_modules': ['mirror_demo'],
                    'validation_probes': ['mirror_demo'],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding='utf-8',
        )

        completed, payload_target, diagnostics_path, result_path = self._run_driver(manifest_path, source='official')
        self.assertEqual(completed.returncode, 0, msg=completed.stdout + '\n' + completed.stderr)
        self.assertTrue((payload_target / 'mirror_demo' / '__init__.py').exists())
        diagnostics = json.loads(diagnostics_path.read_text(encoding='utf-8'))
        result = json.loads(result_path.read_text(encoding='utf-8'))
        self.assertEqual(diagnostics['status'], 'ok')
        self.assertEqual(result['selected_source'], 'mirror')
        attempts = diagnostics.get('download_attempts') or []
        self.assertGreaterEqual(len(attempts), 2)

    def test_driver_repairs_one_package_by_inheriting_existing_semantic_runtime(self) -> None:
        local_repo = TEST_ROOT / 'repair_repo'
        patch_wheel = _build_pure_python_wheel(
            local_repo,
            package_name='patch-demo',
            import_name='patch_demo',
            version='2.0.0',
        )
        runtime_root = TEST_ROOT / 'runtime'
        live_root = runtime_root / 'components' / 'semantic-core-live'
        (live_root / 'base_demo').mkdir(parents=True, exist_ok=True)
        (live_root / 'base_demo' / '__init__.py').write_text("VALUE = 'preserved'\n", encoding='utf-8')
        (live_root / 'patch_demo').mkdir(parents=True, exist_ok=True)
        (live_root / 'patch_demo' / '__init__.py').write_text("__version__ = '1.0.0'\n", encoding='utf-8')
        (live_root / 'patch_demo-1.0.0.dist-info').mkdir(parents=True, exist_ok=True)
        (live_root / '_runtime_validation.json').write_text('{"validated":true}', encoding='utf-8')
        (runtime_root / '_runtime_components.json').write_text(
            json.dumps({'semantic-core': {'path': str(live_root)}}),
            encoding='utf-8',
        )
        manifest_path = TEST_ROOT / 'repair_manifest.json'
        patch_artifact = {
            'name': 'patch-demo',
            'version': '2.0.0',
            'requirement': 'patch-demo==2.0.0',
            'filename': patch_wheel.name,
            'sha256': _sha256(patch_wheel),
            'source_key': 'local',
        }
        manifest_path.write_text(
            json.dumps(
                {
                    'schema_version': 2,
                    'profile': 'cpu',
                    'component': 'semantic-core',
                    'requirements': [
                        {'name': 'base-demo', 'version': '1.0.0', 'requirement': 'base-demo==1.0.0', 'source_key': 'local'},
                        {'name': 'patch-demo', 'version': '2.0.0', 'requirement': 'patch-demo==2.0.0', 'source_key': 'local'},
                    ],
                    'artifacts': [patch_artifact],
                    'source_profiles': {
                        'official': {'local': {'find_links': [str(local_repo)]}},
                        'mirror': {'local': {'find_links': [str(local_repo)]}},
                    },
                    'cleanup_patterns': ['base_demo', 'patch_demo', '*-demo-*.dist-info'],
                    'required_modules': ['base_demo', 'patch_demo'],
                    'validation_probes': ['base_demo', 'patch_demo'],
                    'repair': {
                        'inherit_component': 'semantic-core',
                        'require_validated_existing': True,
                        'minimum_existing_modules': ['base_demo', 'patch_demo'],
                        'cleanup_patterns': ['patch_demo', 'patch_demo-*.dist-info'],
                        'artifacts': [patch_artifact],
                    },
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding='utf-8',
        )

        completed, payload_target, diagnostics_path, result_path = self._run_driver(manifest_path)

        self.assertEqual(completed.returncode, 0, msg=completed.stdout + '\n' + completed.stderr)
        self.assertEqual((payload_target / 'base_demo' / '__init__.py').read_text(encoding='utf-8'), "VALUE = 'preserved'\n")
        self.assertIn("2.0.0", (payload_target / 'patch_demo' / '__init__.py').read_text(encoding='utf-8'))
        self.assertFalse((payload_target / 'patch_demo-1.0.0.dist-info').exists())
        diagnostics = json.loads(diagnostics_path.read_text(encoding='utf-8'))
        result = json.loads(result_path.read_text(encoding='utf-8'))
        self.assertEqual(diagnostics['install_mode'], 'repair')
        self.assertEqual(result['install_mode'], 'repair')
        self.assertEqual(
            [item['filename'] for item in result['downloaded_artifacts']],
            [patch_wheel.name],
        )

    def _write_torch_manifest(
        self,
        path: Path,
        *,
        profile: str,
        torch_version: str,
        torch_wheel: Path,
        patch_wheel: Path,
        local_repo: Path,
    ) -> None:
        torch_artifact = {
            'name': 'torch',
            'version': torch_version,
            'requirement': f'torch=={torch_version}',
            'filename': torch_wheel.name,
            'sha256': _sha256(torch_wheel),
            'source_key': 'local',
        }
        patch_artifact = {
            'name': 'patch-demo',
            'version': '2.0.0',
            'requirement': 'patch-demo==2.0.0',
            'filename': patch_wheel.name,
            'sha256': _sha256(patch_wheel),
            'source_key': 'local',
        }
        path.write_text(
            json.dumps(
                {
                    'schema_version': 2,
                    'profile': profile,
                    'component': 'semantic-core',
                    'requirements': [
                        {'name': 'torch', 'version': torch_version, 'requirement': f'torch=={torch_version}', 'source_key': 'local'},
                        {'name': 'patch-demo', 'version': '2.0.0', 'requirement': 'patch-demo==2.0.0', 'source_key': 'local'},
                    ],
                    'artifacts': [torch_artifact, patch_artifact],
                    'source_profiles': {
                        'official': {'local': {'find_links': [str(local_repo)]}},
                        'mirror': {'local': {'find_links': [str(local_repo)]}},
                    },
                    'cleanup_patterns': ['torch', 'torch-*.dist-info', 'patch_demo', 'patch_demo-*.dist-info'],
                    'required_modules': ['torch', 'patch_demo'],
                    'validation_probes': ['torch', 'patch_demo'],
                    'repair': {
                        'inherit_component': 'semantic-core',
                        'require_validated_existing': True,
                        'minimum_existing_modules': ['torch', 'patch_demo'],
                        'cleanup_patterns': ['patch_demo', 'patch_demo-*.dist-info'],
                        'artifacts': [patch_artifact],
                    },
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding='utf-8',
        )

    def _seed_existing_torch_runtime(
        self,
        *,
        registered_profile: str,
        actual_torch_version: str,
        actual_cuda_build: str | None,
    ) -> Path:
        runtime_root = TEST_ROOT / 'runtime'
        live_root = runtime_root / 'components' / 'semantic-core-existing'
        (live_root / 'torch').mkdir(parents=True, exist_ok=True)
        cuda_literal = repr(actual_cuda_build) if actual_cuda_build else 'None'
        (live_root / 'torch' / 'version.py').write_text(
            f"__version__ = {actual_torch_version!r}\ncuda = {cuda_literal}\n",
            encoding='utf-8',
        )
        (live_root / 'torch' / '__init__.py').write_text(
            "from . import version\n__version__ = version.__version__\n",
            encoding='utf-8',
        )
        dist_dir = live_root / f'torch-{actual_torch_version}.dist-info'
        dist_dir.mkdir(parents=True, exist_ok=True)
        (dist_dir / 'METADATA').write_text(f'Metadata-Version: 2.1\nName: torch\nVersion: {actual_torch_version}\n', encoding='utf-8')
        (live_root / 'patch_demo').mkdir(parents=True, exist_ok=True)
        (live_root / 'patch_demo' / '__init__.py').write_text("__version__ = '1.0.0'\n", encoding='utf-8')
        (live_root / '_runtime_validation.json').write_text('{"validated": true}', encoding='utf-8')
        (runtime_root / '_runtime_components.json').write_text(
            json.dumps({'semantic-core': {'path': str(live_root), 'profile': registered_profile, 'validated': True}}),
            encoding='utf-8',
        )
        return live_root

    def test_cuda_repair_rejects_inheriting_cpu_runtime_and_falls_back_to_full_install(self) -> None:
        local_repo = TEST_ROOT / 'cuda_upgrade_repo'
        cuda_torch_wheel = _build_fake_torch_wheel(local_repo, version='2.10.0+cu128', cuda_build='12.8')
        patch_wheel = _build_pure_python_wheel(local_repo, package_name='patch-demo', import_name='patch_demo', version='2.0.0')
        self._seed_existing_torch_runtime(
            registered_profile='cpu',
            actual_torch_version='2.10.0+cpu',
            actual_cuda_build=None,
        )
        manifest_path = TEST_ROOT / 'cuda_manifest.json'
        self._write_torch_manifest(
            manifest_path,
            profile='cuda',
            torch_version='2.10.0+cu128',
            torch_wheel=cuda_torch_wheel,
            patch_wheel=patch_wheel,
            local_repo=local_repo,
        )

        completed, payload_target, diagnostics_path, result_path = self._run_driver(manifest_path, profile='cuda')
        self.assertEqual(completed.returncode, 0, msg=completed.stdout + '\n' + completed.stderr)
        result = json.loads(result_path.read_text(encoding='utf-8'))
        validation = json.loads((payload_target / '_runtime_validation.json').read_text(encoding='utf-8'))
        self.assertEqual(result['install_mode'], 'full')
        self.assertIn('repair_fallback_reason', result)
        self.assertEqual(result['torch_version'], '2.10.0+cu128')
        self.assertEqual(result['torch_cuda_build'], '12.8')
        self.assertTrue(validation['validated'])
        self.assertEqual(validation['torch_version'], '2.10.0+cu128')
        self.assertEqual(validation['torch_cuda_build'], '12.8')

    def test_cuda_repair_recovers_broken_cuda_registry_with_actual_cpu_torch(self) -> None:
        local_repo = TEST_ROOT / 'cuda_recovery_repo'
        cuda_torch_wheel = _build_fake_torch_wheel(local_repo, version='2.10.0+cu128', cuda_build='12.8')
        patch_wheel = _build_pure_python_wheel(local_repo, package_name='patch-demo', import_name='patch_demo', version='2.0.0')
        # Reproduces Issue #14: registry says cuda, validated=true, but actual torch is 2.10.0+cpu.
        self._seed_existing_torch_runtime(
            registered_profile='cuda',
            actual_torch_version='2.10.0+cpu',
            actual_cuda_build=None,
        )
        manifest_path = TEST_ROOT / 'cuda_recovery_manifest.json'
        self._write_torch_manifest(
            manifest_path,
            profile='cuda',
            torch_version='2.10.0+cu128',
            torch_wheel=cuda_torch_wheel,
            patch_wheel=patch_wheel,
            local_repo=local_repo,
        )

        completed, payload_target, _, result_path = self._run_driver(manifest_path, profile='cuda')
        self.assertEqual(completed.returncode, 0, msg=completed.stdout + '\n' + completed.stderr)
        result = json.loads(result_path.read_text(encoding='utf-8'))
        self.assertEqual(result['install_mode'], 'full')
        self.assertIn('2.10.0+cpu', result.get('repair_fallback_reason', ''))
        self.assertEqual(result['torch_version'], '2.10.0+cu128')
        self.assertEqual(result['torch_cuda_build'], '12.8')
        self.assertIn(cuda_torch_wheel.name, [item['filename'] for item in result['downloaded_artifacts']])

    def test_valid_cuda_runtime_preserves_incremental_repair(self) -> None:
        local_repo = TEST_ROOT / 'cuda_incremental_repo'
        cuda_torch_wheel = _build_fake_torch_wheel(local_repo, version='2.10.0+cu128', cuda_build='12.8')
        patch_wheel = _build_pure_python_wheel(local_repo, package_name='patch-demo', import_name='patch_demo', version='2.0.0')
        self._seed_existing_torch_runtime(
            registered_profile='cuda',
            actual_torch_version='2.10.0+cu128',
            actual_cuda_build='12.8',
        )
        manifest_path = TEST_ROOT / 'cuda_incremental_manifest.json'
        self._write_torch_manifest(
            manifest_path,
            profile='cuda',
            torch_version='2.10.0+cu128',
            torch_wheel=cuda_torch_wheel,
            patch_wheel=patch_wheel,
            local_repo=local_repo,
        )

        completed, payload_target, _, result_path = self._run_driver(manifest_path, profile='cuda')
        self.assertEqual(completed.returncode, 0, msg=completed.stdout + '\n' + completed.stderr)
        result = json.loads(result_path.read_text(encoding='utf-8'))
        self.assertEqual(result['install_mode'], 'repair')
        self.assertEqual([item['filename'] for item in result['downloaded_artifacts']], [patch_wheel.name])
        self.assertEqual(result['torch_version'], '2.10.0+cu128')
        self.assertEqual(result['torch_cuda_build'], '12.8')

    def test_validation_rejects_mismatched_torch_build_and_never_marks_validated(self) -> None:
        local_repo = TEST_ROOT / 'mismatch_repo'
        # Wheel claims version 2.10.0+cu128 in filename/metadata, but runtime code reports CPU build.
        bad_wheel = _build_fake_torch_wheel(local_repo, version='2.10.0+cpu', cuda_build=None)
        patch_wheel = _build_pure_python_wheel(local_repo, package_name='patch-demo', import_name='patch_demo', version='2.0.0')
        manifest_path = TEST_ROOT / 'mismatch_manifest.json'
        # Target manifest expects cuda (2.10.0+cu128), while artifact points to the CPU wheel.
        manifest_path.write_text(
            json.dumps(
                {
                    'schema_version': 2,
                    'profile': 'cuda',
                    'component': 'semantic-core',
                    'requirements': [
                        {'name': 'torch', 'version': '2.10.0+cu128', 'requirement': 'torch==2.10.0+cu128', 'source_key': 'local'},
                        {'name': 'patch-demo', 'version': '2.0.0', 'requirement': 'patch-demo==2.0.0', 'source_key': 'local'},
                    ],
                    'artifacts': [
                        {
                            'name': 'torch',
                            'version': '2.10.0+cpu',
                            'requirement': 'torch==2.10.0+cpu',
                            'filename': bad_wheel.name,
                            'sha256': _sha256(bad_wheel),
                            'source_key': 'local',
                        },
                        {
                            'name': 'patch-demo',
                            'version': '2.0.0',
                            'requirement': 'patch-demo==2.0.0',
                            'filename': patch_wheel.name,
                            'sha256': _sha256(patch_wheel),
                            'source_key': 'local',
                        },
                    ],
                    'source_profiles': {
                        'official': {'local': {'find_links': [str(local_repo)]}},
                        'mirror': {'local': {'find_links': [str(local_repo)]}},
                    },
                    'cleanup_patterns': ['torch', 'patch_demo'],
                    'required_modules': ['torch', 'patch_demo'],
                    'validation_probes': ['torch', 'patch_demo'],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding='utf-8',
        )

        completed, payload_target, _, result_path = self._run_driver(manifest_path, profile='cuda')
        self.assertNotEqual(completed.returncode, 0)
        result = json.loads(result_path.read_text(encoding='utf-8'))
        self.assertEqual(result['status'], 'error')
        self.assertIn('torch', result.get('error_message', '').lower())
        self.assertFalse((payload_target / '_runtime_validation.json').exists())

    def test_incremental_repair_never_mutates_existing_live_metadata_on_success_or_failure(self) -> None:
        local_repo = TEST_ROOT / 'isolation_repo'
        cuda_torch_wheel = _build_fake_torch_wheel(local_repo, version='2.10.0+cu128', cuda_build='12.8')
        good_patch_wheel = _build_pure_python_wheel(
            local_repo,
            package_name='patch-demo',
            import_name='patch_demo',
            version='2.0.0',
        )
        live_root = self._seed_existing_torch_runtime(
            registered_profile='cuda',
            actual_torch_version='2.10.0+cu128',
            actual_cuda_build='12.8',
        )
        orig_manifest = '{"profile": "cuda", "sentinel": "keep-manifest"}\n'
        orig_bootstrap = '{"python_exe": "orig-python", "sentinel": "keep-bootstrap"}\n'
        orig_validation = '{"validated": true, "sentinel": "keep-validation"}\n'
        (live_root / '_runtime_manifest.json').write_text(orig_manifest, encoding='utf-8')
        (live_root / '_runtime_bootstrap.json').write_text(orig_bootstrap, encoding='utf-8')
        (live_root / '_runtime_validation.json').write_text(orig_validation, encoding='utf-8')

        # 1) Successful incremental repair must not touch live_root metadata files.
        ok_manifest = TEST_ROOT / 'isolation_ok_manifest.json'
        self._write_torch_manifest(
            ok_manifest,
            profile='cuda',
            torch_version='2.10.0+cu128',
            torch_wheel=cuda_torch_wheel,
            patch_wheel=good_patch_wheel,
            local_repo=local_repo,
        )
        completed_ok, _, _, result_ok_path = self._run_driver(ok_manifest, profile='cuda', payload_name='semantic-core-ok')
        self.assertEqual(completed_ok.returncode, 0, msg=completed_ok.stdout + '\n' + completed_ok.stderr)
        self.assertEqual(json.loads(result_ok_path.read_text(encoding='utf-8'))['install_mode'], 'repair')
        self.assertEqual((live_root / '_runtime_manifest.json').read_text(encoding='utf-8'), orig_manifest)
        self.assertEqual((live_root / '_runtime_bootstrap.json').read_text(encoding='utf-8'), orig_bootstrap)
        self.assertEqual((live_root / '_runtime_validation.json').read_text(encoding='utf-8'), orig_validation)

        # 2) Failed incremental repair (validation error) must also leave live_root metadata untouched.
        bad_repo = TEST_ROOT / 'isolation_bad_repo'
        bad_patch_wheel = _build_pure_python_wheel(
            bad_repo,
            package_name='patch-demo',
            import_name='patch_demo',
            version='2.0.1',
            init_body='raise RuntimeError("boom during validation")\n',
        )
        bad_manifest = TEST_ROOT / 'isolation_bad_manifest.json'
        self._write_torch_manifest(
            bad_manifest,
            profile='cuda',
            torch_version='2.10.0+cu128',
            torch_wheel=cuda_torch_wheel,
            patch_wheel=bad_patch_wheel,
            local_repo=bad_repo,
        )
        completed_bad, payload_bad, _, result_bad_path = self._run_driver(bad_manifest, profile='cuda', payload_name='semantic-core-bad')
        self.assertNotEqual(completed_bad.returncode, 0)
        self.assertEqual(json.loads(result_bad_path.read_text(encoding='utf-8'))['status'], 'error')
        self.assertFalse((payload_bad / '_runtime_validation.json').exists())
        self.assertEqual((live_root / '_runtime_manifest.json').read_text(encoding='utf-8'), orig_manifest)
        self.assertEqual((live_root / '_runtime_bootstrap.json').read_text(encoding='utf-8'), orig_bootstrap)
        self.assertEqual((live_root / '_runtime_validation.json').read_text(encoding='utf-8'), orig_validation)


if __name__ == '__main__':
    unittest.main()
