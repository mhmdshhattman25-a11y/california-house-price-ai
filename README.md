# California House Price Prediction AI

An interactive Machine Learning web application built with **Streamlit** and **Scikit-Learn** to predict housing prices and classify property tiers across California, complete with 3D spatial mapping and financial simulation.

## Key Features
- **Price & Tier Prediction:** Uses trained Scikit-Learn models (`house_price_model.pkl`, `house_price_classifier.pkl`) and scaling (`house_price_scaler.pkl`) to estimate house values and categories.
- **3D Geospatial Visualization:** Interactive mapping powered by `pydeck` to explore California housing locations and features.
- **Financial Simulation:** Helps evaluate property affordability and financial scenarios interactively.

## Project Structure
```text
House_price_prediction/
├── app.py
├── requirements.txt
├── .gitignore
├── house_price_model.pkl
├── house_price_classifier.pkl
├── house_price_scaler.pkl
└── README.md
