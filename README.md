# STAGE-I Project – Speech Quality Classification & Recommendation System

## Project Overview

This project was developed as part of the STAGE-I problem statement.  
The objective was to:

1. Create a dataset
2. Analyze and preprocess the dataset
3. Train and test machine learning models
4. Generate output with a recommendation system

The final system classifies speech audio into:
- Clean Speech
- Noisy Speech

Based on prediction, the system provides a recommendation.


##  Problem Statement Objectives

###  Objective 1 – Dataset Creation
- Used Free Spoken Digit Dataset (FSDD)
- Organized audio into:
  - clean_speech
  - noisy_speech
- Generated noisy samples artificially using noise addition script


###  Objective 2 – Data Analysis & Feature Extraction
- Extracted MFCC (Mel Frequency Cepstral Coefficients)
- Used 13 MFCC features
- Converted audio signals into numerical feature vectors
- Stored processed features into CSV format


###  Objective 3 – Model Training & Testing

Trained two machine learning models:
- Random Forest Classifier
- Support Vector Machine (SVM)

Evaluation Metrics:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

Both models achieved high accuracy on test data.


###  Objective 4 – Recommendation System

Based on model prediction:
If speech is:
- Clean → No enhancement required
- Noisy → Apply speech enhancement
This completes the required output recommendation system.


##  GUI Implementation

Developed a simple Tkinter-based GUI where:
- User uploads .wav audio file
- System extracts MFCC features
- Model predicts speech quality
- Recommendation is displayed instantly


##  Technologies Used

- Python
- Librosa (Audio Processing)
- Scikit-learn (ML Models)
- Pandas & NumPy
- Tkinter (GUI)
- Joblib (Model Saving)


##  Project Structure

MLProject/
│
├── dataset/
│ └── audio/
  |__test_speech/
│ ├── clean_speech/
│ └── noisy_speech/
│
├── create_noisy_data.py
├── train_model.py
├── gui_app.py
├── speech_model.pkl
├── processed_data.csv
└── README.md


##  Workflow Summary

1. Audio Collection
2. Noise Generation
3. Feature Extraction (MFCC)
4. Data Preprocessing
5. Model Training
6. Model Evaluation
7. GUI Deployment
8. Recommendation Output


##  Final Output
The system successfully:
- Classifies speech quality
- Provides recommendation
- Demonstrates complete ML pipeline
- Meets all STAGE-I objectives

