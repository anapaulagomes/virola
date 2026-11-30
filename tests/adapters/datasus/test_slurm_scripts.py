"""Run the DATASUS SLURM scripts with bash against a fake project and a stub `uv`."""

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO_BIN_DIR = Path(__file__).resolve().parents[3] / "vir" / "adapters" / "datasus" / "bin"
JOB_ID = "4242"
SHARED_DB_CONTENT = "shared database\n"

# Records what the SLURM script handed to `uv run`, then fakes the files the real
# command writes under DATA_DIR (listed in STUB_OUTPUTS) and the ablation --output dir.
STUB_UV = """#!/usr/bin/env bash
set -euo pipefail
call_number="$(find "$STUB_LOG_DIR" -type f | wc -l | tr -d ' ')"
{
    echo "args=$*"
    echo "DATA_DIR=$DATA_DIR"
    echo "RAW_DATA_DIR=${RAW_DATA_DIR:-}"
    echo "NUMBER_OF_THREADS=${NUMBER_OF_THREADS:-}"
    echo "SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-}"
    echo "staged=$(cd "$DATA_DIR" && find . -type f | sort | tr '\\n' ' ')"
} > "$STUB_LOG_DIR/call_$call_number.txt"

if [[ -f "$DATA_DIR/virola.db" ]]; then
    echo "written by job" >> "$DATA_DIR/virola.db"
fi
for relative_path in ${STUB_OUTPUTS:-}; do
    mkdir -p "$(dirname "$DATA_DIR/$relative_path")"
    echo "output" > "$DATA_DIR/$relative_path"
done

previous=""
for argument in "$@"; do
    if [[ "$previous" == "--output" ]]; then
        mkdir -p "$argument"
        echo "metric" > "$argument/ablation_results.csv"
    fi
    previous="$argument"
done

for argument in "$@"; do
    if [[ "$argument" == "${STUB_FAIL_ON:-}" ]]; then
        exit 1
    fi
done
"""

DEFAULT_ENV_FILE = """DATA_DIR={shared_data}
RAW_DATA_DIR=
NUMBER_OF_THREADS=
SLURM_CPUS_PER_TASK=
LLM_MODEL=
"""


@dataclass(frozen=True)
class FakeProject:
    root: Path
    shared_data: Path
    localscratch: Path
    stub_bin: Path
    stub_log: Path
    home: Path

    @property
    def work_dir(self) -> Path:
        return self.localscratch / "tester" / JOB_ID

    def results_dir(self, job_name: str) -> Path:
        return self.shared_data / "results" / f"{job_name}_{JOB_ID}"

    def write_env(self, content: str) -> None:
        (self.root / ".env").write_text(content)

    def run(
        self, script_name: str, extra_env: dict[str, str], *, under_slurm: bool = True
    ) -> subprocess.CompletedProcess[str]:
        env = {
            "PATH": f"{self.stub_bin}:/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": str(self.home),
            "USER": "tester",
            "STUB_LOG_DIR": str(self.stub_log),
            "LOCALSCRATCH_ROOT": str(self.localscratch),
        }
        if under_slurm:
            env |= {
                "SLURM_JOB_ID": JOB_ID,
                "SLURM_SUBMIT_DIR": str(self.root),
                "SLURM_CPUS_PER_TASK": "8",
            }
        env |= extra_env
        script = self.root / "vir" / "adapters" / "datasus" / "bin" / script_name
        return subprocess.run(
            [_bash(), str(script)],
            check=False,
            capture_output=True,
            text=True,
            env=env,
            cwd=self.home,
        )

    def calls(self) -> list[dict[str, str]]:
        call_files = sorted(
            self.stub_log.glob("call_*.txt"), key=lambda path: int(path.stem.split("_")[1])
        )
        return [_parse_call(call_file) for call_file in call_files]


def _bash() -> str:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not available")
    return bash


def _parse_call(call_file: Path) -> dict[str, str]:
    lines = call_file.read_text().splitlines()
    return dict(line.split("=", 1) for line in lines)


def _staged(call: dict[str, str]) -> list[str]:
    return call["staged"].split()


@pytest.fixture
def project(tmp_path: Path) -> FakeProject:
    root = tmp_path / "project"
    bin_dir = root / "vir" / "adapters" / "datasus" / "bin"
    shutil.copytree(REPO_BIN_DIR, bin_dir)
    (bin_dir / "cities.txt").write_text("Belo Horizonte\nSalvador\n")

    venv_bin = root / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "activate").write_text("")

    shared_data = tmp_path / "shared" / "data"
    for relative_path, content in {
        "virola.db": SHARED_DB_CONTENT,
        "processed/cid10_ciap2_ab.csv": "code\n",
        "processed/prepared_belo_horizonte.parquet": "prepared\n",
        "interim/cleaned_base_belo_horizonte.parquet": "cleaned\n",
        "views/clinical/cache.db": "cache\n",
        "raw/export.parquet": "raw\n",
    }.items():
        path = shared_data / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    stub_bin = tmp_path / "stub_bin"
    stub_bin.mkdir()
    stub_uv = stub_bin / "uv"
    stub_uv.write_text(STUB_UV)
    stub_uv.chmod(0o755)

    stub_log = tmp_path / "stub_log"
    stub_log.mkdir()
    home = tmp_path / "home"
    home.mkdir()

    fake_project = FakeProject(
        root=root,
        shared_data=shared_data,
        localscratch=tmp_path / "localscratch",
        stub_bin=stub_bin,
        stub_log=stub_log,
        home=home,
    )
    fake_project.write_env(DEFAULT_ENV_FILE.format(shared_data=shared_data))
    return fake_project


PIPELINE_ENV = {"SLURM_JOB_NAME": "virola_pipeline"}
ABLATION_ENV = {"SLURM_JOB_NAME": "virola_ablation", "SLURM_ARRAY_TASK_ID": "1"}


class TestSlurmPipeline:
    def test_moves_data_dir_to_localscratch_even_when_env_sets_it(self, project):
        result = project.run("slurm_pipeline.sh", PIPELINE_ENV)

        assert result.returncode == 0, result.stderr
        calls = project.calls()
        assert [call["DATA_DIR"] for call in calls] == [str(project.work_dir / "data")] * 2

    def test_points_raw_data_dir_at_shared_raw_when_unset(self, project):
        project.run("slurm_pipeline.sh", PIPELINE_ENV)

        assert project.calls()[0]["RAW_DATA_DIR"] == str(project.shared_data / "raw")

    def test_keeps_raw_data_dir_from_env(self, project, tmp_path):
        custom_raw = tmp_path / "elsewhere" / "raw"
        project.write_env(f"DATA_DIR={project.shared_data}\nRAW_DATA_DIR={custom_raw}\n")

        project.run("slurm_pipeline.sh", PIPELINE_ENV)

        assert project.calls()[0]["RAW_DATA_DIR"] == str(custom_raw)

    def test_resolves_relative_data_dir_against_project_root(self, project, tmp_path):
        project.write_env("DATA_DIR=data\n")
        (project.root / "data").mkdir()
        (project.root / "data" / "virola.db").write_text(SHARED_DB_CONTENT)

        result = project.run("slurm_pipeline.sh", PIPELINE_ENV)

        assert result.returncode == 0, result.stderr
        assert project.calls()[0]["RAW_DATA_DIR"] == str(project.root / "data" / "raw")
        assert _staged(project.calls()[0]) == ["./virola.db"]

    def test_keeps_slurm_cpu_count_when_env_has_empty_assignments(self, project):
        project.run("slurm_pipeline.sh", PIPELINE_ENV)

        call = project.calls()[0]
        assert (call["SLURM_CPUS_PER_TASK"], call["NUMBER_OF_THREADS"]) == ("8", "8")

    def test_stages_only_the_database(self, project):
        project.run("slurm_pipeline.sh", PIPELINE_ENV)

        call = project.calls()[0]
        assert _staged(call) == ["./virola.db"]

    def test_stages_cleaned_interim_files_when_cleaning_is_skipped(self, project):
        project.run("slurm_pipeline.sh", PIPELINE_ENV | {"EXTRA_ARGS": "--skip-clean"})

        call = project.calls()[0]
        assert _staged(call) == ["./interim/cleaned_base_belo_horizonte.parquet", "./virola.db"]
        assert call["args"] == "run --active vir pipeline run Belo Horizonte --skip-clean"

    def test_copies_outputs_to_per_job_results_dir(self, project):
        outputs = (
            "runs/7.parquet processed/prepared_salvador.parquet "
            "interim/cleaned_base_salvador.parquet views/clinical/new_cache.db "
            "clustering/clusters-description/cache.db"
        )

        result = project.run("slurm_pipeline.sh", PIPELINE_ENV | {"STUB_OUTPUTS": outputs})

        assert result.returncode == 0, result.stderr
        results_dir = project.results_dir("virola_pipeline")
        copied = sorted(
            str(path.relative_to(results_dir)) for path in results_dir.rglob("*") if path.is_file()
        )
        assert copied == [
            "interim/cleaned_base_salvador.parquet",
            "processed/prepared_salvador.parquet",
            "runs/7.parquet",
            "virola.db",
        ]
        expected_db = SHARED_DB_CONTENT + "written by job\n" * 2
        assert (results_dir / "virola.db").read_text() == expected_db

    def test_does_not_copy_back_staged_interim_files_when_cleaning_is_skipped(self, project):
        project.run("slurm_pipeline.sh", PIPELINE_ENV | {"EXTRA_ARGS": "--skip-clean"})

        assert (project.results_dir("virola_pipeline") / "interim").exists() is False

    def test_copies_outputs_back_when_a_city_fails(self, project):
        result = project.run(
            "slurm_pipeline.sh",
            PIPELINE_ENV | {"STUB_FAIL_ON": "Salvador", "STUB_OUTPUTS": "runs/7.parquet"},
        )

        assert result.returncode == 1
        assert "Failed cities: Salvador" in result.stderr
        assert (project.results_dir("virola_pipeline") / "runs" / "7.parquet").exists()
        assert project.work_dir.exists() is False

    def test_tars_output_dirs_with_many_files(self, project):
        outputs = " ".join(f"outputs/datasus/figure_{index}.pdf" for index in range(120))

        project.run("slurm_pipeline.sh", PIPELINE_ENV | {"STUB_OUTPUTS": outputs})

        results_dir = project.results_dir("virola_pipeline")
        assert (results_dir / "outputs").exists() is False
        listing = subprocess.run(
            ["tar", "-tf", str(results_dir / "outputs.tar")],
            check=True,
            capture_output=True,
            text=True,
        )
        archived_files = [name for name in listing.stdout.split() if name.endswith(".pdf")]
        assert len(archived_files) == 120

    def test_removes_work_dir_at_exit(self, project):
        project.run("slurm_pipeline.sh", PIPELINE_ENV)

        assert project.work_dir.exists() is False

    def test_leaves_shared_database_untouched(self, project):
        project.run("slurm_pipeline.sh", PIPELINE_ENV)

        assert (project.shared_data / "virola.db").read_text() == SHARED_DB_CONTENT

    def test_outside_slurm_uses_data_dir_from_env(self, project):
        result = project.run("slurm_pipeline.sh", {}, under_slurm=False)

        assert result.returncode == 0, result.stderr
        call = project.calls()[0]
        assert call["DATA_DIR"] == str(project.shared_data)
        assert project.localscratch.exists() is False
        assert (project.shared_data / "results").exists() is False
        assert (project.shared_data / "virola.db").read_text() == (
            SHARED_DB_CONTENT + "written by job\n" * 2
        )


class TestSlurmAblation:
    def test_runs_in_localscratch_with_runs_and_prepared_datasets(self, project):
        result = project.run("slurm_ablation.sh", ABLATION_ENV)

        assert result.returncode == 0, result.stderr
        call = project.calls()[0]
        work_data_dir = project.work_dir / "data"
        assert call["DATA_DIR"] == str(work_data_dir)
        assert (call["SLURM_CPUS_PER_TASK"], call["NUMBER_OF_THREADS"]) == ("8", "8")
        assert _staged(call) == ["./processed/prepared_belo_horizonte.parquet", "./virola.db"]
        assert call["args"] == (
            "run --active vir validate ablation --city Salvador --permutations 1000 "
            f"--output {work_data_dir / 'validation' / 'ablation'}"
        )

    def test_copies_validation_and_outputs_but_not_the_database(self, project):
        outputs = "outputs/datasus/ablation_metrics.pdf"

        project.run("slurm_ablation.sh", ABLATION_ENV | {"STUB_OUTPUTS": outputs})

        results_dir = project.results_dir("virola_ablation")
        copied = sorted(
            str(path.relative_to(results_dir)) for path in results_dir.rglob("*") if path.is_file()
        )
        assert copied == [
            "outputs/datasus/ablation_metrics.pdf",
            "validation/ablation/ablation_results.csv",
        ]
        assert (project.shared_data / "virola.db").read_text() == SHARED_DB_CONTENT
        assert project.work_dir.exists() is False
