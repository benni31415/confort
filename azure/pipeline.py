"""Builds and submits the training pipeline.

    python azure/pipeline.py                       # bootstrapping, against self
    python azure/pipeline.py --from-version 3      # continue confort:3 with training against self only

The workspace is read from --subscription/--resource-group/--workspace or from a config.json
(downloadable in the Azure portal).
"""
import argparse
import subprocess
from pathlib import Path

from azure.ai.ml import Input, MLClient, Output, command, dsl
from azure.ai.ml.entities import AmlCompute, BuildContext, Environment
from azure.core.exceptions import ResourceNotFoundError
from azure.identity import DefaultAzureCredential

ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "confort"


def component(name, script, arguments, **kwargs):
    return command(
        name=name,
        code=str(ROOT),
        command=f"PYTHONPATH=. python azure/components/{script} {arguments}",
        environment=Environment(
            name="confort-training",
            build=BuildContext(path=str(ROOT / "azure" / "environment"))),
        **kwargs)


def build_pipeline(compute, max_epochs=20000, max_drop=15.0, from_version=None, git_commit="unknown"):
    bootstrapping = component(
        "bootstrapping", "train_bootstrapping.py",
        "--checkpoint ${{outputs.checkpoint}} --git-commit ${{inputs.git_commit}}",
        inputs={"git_commit": Input(type="string")},
        outputs={"checkpoint": Output(type="uri_folder")})

    source = ("--initial-model ${{inputs.initial_model}}" if from_version
              else "--checkpoint ${{inputs.checkpoint}}")
    against_self = component(
        "against_self", "train_against_self.py",
        source + " --reinforced ${{outputs.reinforced}} --max-epochs ${{inputs.max_epochs}} "
        "--max-drop ${{inputs.max_drop}} --git-commit ${{inputs.git_commit}}",
        inputs={
            ("initial_model" if from_version else "checkpoint"):
                Input(type="mlflow_model" if from_version else "uri_folder"),
            "max_epochs": Input(type="integer"),
            "max_drop": Input(type="number"),
            "git_commit": Input(type="string"),
        },
        outputs={"reinforced": Output(type="uri_folder")},
        # Training is random, so results of an earlier run must not be reused. The bootstrapping step
        # keeps the default: it is reused while code and environment are unchanged.
        is_deterministic=False)

    @dsl.pipeline(compute=compute, experiment_name="confort", description="Trains the Confort model")
    def confort_pipeline():
        if from_version:
            start = {"initial_model": Input(type="mlflow_model", path=f"azureml:{MODEL_NAME}:{from_version}")}
        else:
            start = {"checkpoint": bootstrapping(git_commit=git_commit).outputs.checkpoint}
        against_self(max_epochs=max_epochs, max_drop=max_drop, git_commit=git_commit, **start)

    return confort_pipeline()


def ensure_compute(client, name, size):
    try:
        client.compute.get(name)
    except ResourceNotFoundError:
        print(f"Creating compute cluster {name} ({size})")
        client.compute.begin_create_or_update(AmlCompute(
            name=name, size=size, min_instances=0, max_instances=1,
            idle_time_before_scale_down=300)).result()


def current_commit():
    result = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT,
                            capture_output=True, text=True)
    return result.stdout.strip() or "unknown"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subscription")
    parser.add_argument("--resource-group")
    parser.add_argument("--workspace")
    parser.add_argument("--compute", default="gpu-cluster")
    parser.add_argument("--vm-size", default="Standard_NC4as_T4_v3", help="used if the cluster is created")
    parser.add_argument("--max-epochs", type=int, default=20000, help="limit for training against self")
    parser.add_argument("--max-drop", type=float, default=15.0, help="games won per 100")
    parser.add_argument("--from-version", type=int, help="model version to continue from")
    args = parser.parse_args()

    credential = DefaultAzureCredential()
    if args.subscription and args.resource_group and args.workspace:
        client = MLClient(credential, args.subscription, args.resource_group, args.workspace)
    else:
        client = MLClient.from_config(credential, path=str(ROOT))

    ensure_compute(client, args.compute, args.vm_size)
    job = client.jobs.create_or_update(build_pipeline(
        args.compute, args.max_epochs, args.max_drop, args.from_version, current_commit()))
    print(f"Submitted {job.name}: {job.studio_url}")


if __name__ == "__main__":
    main()
