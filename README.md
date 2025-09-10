# Content-Monetization

A Streamlit web application to predict YouTube ad revenue per minute based on video metrics such as views, likes, comments, video length, and category.

## Features

- **Interactive UI:** Enter video details and get instant revenue predictions.
- **Custom Theme:** Light sky blue background for a pleasant user experience.
- **ML Powered:** Uses a trained machine learning pipeline for predictions.
- **Error Handling:** Informs the user if the model pipeline is missing.

## Project Structure

```
Content-Monetization/
├── data/
│   └── processed/
│       └── pipeline.joblib
├── models/
│   └── pipeline.joblib
├── src/
│   ├── app.py
│   └── (other scripts)
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Clone the Repository

```sh
git clone https://github.com/yourusername/Content-Monetization.git
cd Content-Monetization
```

### 2. Install Dependencies

```sh
pip install -r requirements.txt
```

### 3. Prepare the Model

- Ensure you have a trained model pipeline saved as `pipeline.joblib` in either `data/processed/` or `models/`.
- If not, run your model training script (e.g., `modelling.py`) to generate it.

### 4. Run the App

```sh
streamlit run src/app.py
```

## Usage

1. Open the app in your browser (Streamlit will provide a local URL).
2. Enter the number of views, likes, comments, video length (in minutes), and select a category.
3. Click **Predict Revenue** to see the estimated ad revenue per minute.

## Requirements

- Python 3.8+
- Streamlit
- pandas
- joblib
- scikit-learn

(See `requirements.txt` for the full list.)

## Notes

- The app will display an error if `pipeline.joblib` is missing.
- Make sure the input feature names match those used during model training.

## License

MIT License

---

Made with ❤️ using