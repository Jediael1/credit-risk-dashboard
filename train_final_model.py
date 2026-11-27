from src.data_loader import load_data
from src.credit_score_model import train_final_model, save_model

# Load the dataset
df = load_data()

# Train on the complete dataset
final_model = train_final_model(df)

# Save the trained pipeline
model_path = save_model(final_model)

print(f"Final model saved successfully: {model_path}")