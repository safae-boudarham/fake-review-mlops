import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

TRACKING_URI = "http://localhost:5000"
MODEL_NAME = "fake-review-detection"
RUN_ID = "ac66ba24f40e40469cb233d99304e056"
VERSION = 1  # remplace par le numéro de version créé à l'étape 6

mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient(tracking_uri=TRACKING_URI)

# 1. Charger le modèle par Run ID
model_from_run = mlflow.sklearn.load_model(f"runs:/{RUN_ID}/model")

# 2. Charger le modèle par alias @challenger
challenger_model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@challenger")

# 3. Promouvoir le challenger en @champion
client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="champion",
    version=VERSION,
)

# 4. Vérifier le chargement côté serving / API via @champion
champion_model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
