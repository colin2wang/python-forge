"""MLflow auto-cleanup script (GPU server scheduled deployment)
- Delete runs with FAILED status + run_name is test
- Keep FINISHED runs
"""
import mlflow
mlflow.set_tracking_uri("sqlite:////home/bwang/forge/mlflow_db/mlflow.db")

# Find runs to delete
client = mlflow.tracking.MlflowClient()
deleted = 0
for exp in client.search_experiments():
    runs = client.search_runs(experiment_ids=[exp.experiment_id], max_results=100)
    for run in runs:
        if run.info.status == 'FAILED' or (run.data.tags.get('test') == 'gc'):
            try:
                client.delete_run(run.info.run_id)
                print(f"✅ Deleted run: {run.info.run_id[:16]} ({run.info.status})")
                deleted += 1
            except Exception as e:
                print(f"⚠️ Delete failed {run.info.run_id}: {e}")

print(f"\nTotal deleted: {deleted}")