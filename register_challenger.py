import mlflow
from mlflow.tracking import MlflowClient

tracking_uri = "http://localhost:5000"
model_name = "fake-review-detection"
run_id = "ac66ba24f40e40469cb233d99304e056"

mlflow.set_tracking_uri(tracking_uri)

# 1. Enregistrer le modèle du run dans le Model Registry
mv = mlflow.register_model(
    model_uri=f"runs:/{run_id}/model",
    name=model_name,
)

# 2. Assigner l'alias @challenger et le tag validation_status
client = MlflowClient(tracking_uri=tracking_uri)
client.set_registered_model_alias(
    name=model_name,
    alias="challenger",
    version=mv.version,
)
client.set_model_version_tag(
    name=model_name,
    version=mv.version,
    key="validation_status",
    value="pending_gate",
)

print(f"Modèle enregistré : {model_name} v{mv.version} (@challenger)")
