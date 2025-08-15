from PyQt5 import QtWidgets
import sys
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import re

# Helper functions

def load_data(train_path, validation_path):
    """Load and preprocess the dataset."""
    df_train = pd.read_csv(train_path)
    df_validation = pd.read_csv(validation_path)
    df_train.columns = ['ID', 'Category', 'Sentiment', 'Tweet']
    df_validation.columns = ['ID', 'Category', 'Sentiment', 'Tweet']
    df_train.dropna(subset=['Tweet'], inplace=True)
    df_validation.dropna(subset=['Tweet'], inplace=True)
    return df_train, df_validation

def perform_eda(df, dataset_name):
    """Perform exploratory data analysis."""
    sentiment_counts = df['Sentiment'].value_counts()
    plt.figure(figsize=(8, 6))
    sns.countplot(x='Sentiment', data=df, palette='viridis', order=sentiment_counts.index)
    plt.title(f'Sentiment Distribution ({dataset_name})')
    plt.ylabel('Count')
    plt.xlabel('Sentiment')
    plt.show()

def clean_tweet(tweet):
    """Cleans a single tweet."""
    tweet = tweet.lower()
    tweet = re.sub(r'http\S+|www\S+|https\S+', '', tweet, flags=re.MULTILINE)
    tweet = re.sub(r'@\w+', '', tweet)
    tweet = re.sub(r'[^A-Za-z0-9\s]', '', tweet)
    tweet = re.sub(r'\s+', ' ', tweet).strip()
    return tweet

def clean_data(df_train, df_validation):
    """Applies tweet cleaning and removes duplicates."""
    df_train['Cleaned_Tweet'] = df_train['Tweet'].apply(clean_tweet)
    df_validation['Cleaned_Tweet'] = df_validation['Tweet'].apply(clean_tweet)
    df_train.drop_duplicates(subset=['Cleaned_Tweet'], inplace=True)
    df_validation.drop_duplicates(subset=['Cleaned_Tweet'], inplace=True)
    return df_train, df_validation

def preprocess_data(df_train, df_validation):
    """Preprocess the data for modeling."""
    tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
    X_train = tfidf.fit_transform(df_train['Cleaned_Tweet']).toarray()
    X_validation = tfidf.transform(df_validation['Cleaned_Tweet']).toarray()
    y_train = df_train['Sentiment']
    y_validation = df_validation['Sentiment']
    return X_train, X_validation, y_train, y_validation

def train_model(model_name, X_train, y_train, X_test, y_test):
    """Train and evaluate the model."""
    if model_name == 'Logistic Regression':
        # Standardize the data
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        # Create Logistic Regression model with increased iterations
        model = LogisticRegression(max_iter=500)
    elif model_name == 'Random Forest':
        model = RandomForestClassifier()
    else:
        return "Invalid Model Selected!"

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = classification_report(y_test, y_pred, output_dict=False)
    return metrics

# Main PyQt5 application

class SentimentAnalysisApp(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.init_ui()

    def init_ui(self):
        # Layouts and widgets
        self.layout = QtWidgets.QVBoxLayout()

        self.dropdown = QtWidgets.QComboBox()
        self.dropdown.addItems([
            'Select an operation',
            'Load Data',
            'EDA',
            'Data Cleaning',
            'Train Model (Logistic Regression)',
            'Train Model (Random Forest)'
        ])
        self.layout.addWidget(self.dropdown)

        self.result_area = QtWidgets.QTextBrowser()
        self.layout.addWidget(self.result_area)

        self.run_button = QtWidgets.QPushButton('Run')
        self.layout.addWidget(self.run_button)

        self.setLayout(self.layout)

        # Connect signals
        self.run_button.clicked.connect(self.run_selected_operation)

        # Data storage
        self.df_train = None
        self.df_validation = None
        self.X_train, self.X_validation, self.y_train, self.y_validation = None, None, None, None

    def run_selected_operation(self):
        operation = self.dropdown.currentText()

        if operation == 'Load Data':
            train_path = './twitter_training.csv'
            validation_path = './twitter_validation.csv'
            self.df_train, self.df_validation = load_data(train_path, validation_path)
            self.result_area.append("Data loaded successfully!")
        elif operation == 'EDA':
            if self.df_train is not None:
                perform_eda(self.df_train, 'Training Dataset')
                self.result_area.append("EDA performed successfully!")
            else:
                self.result_area.append("Please load the data first!")
        elif operation == 'Data Cleaning':
            if self.df_train is not None and self.df_validation is not None:
                self.df_train, self.df_validation = clean_data(self.df_train, self.df_validation)
                self.result_area.append("Data cleaning completed successfully!")
                self.result_area.append("Sample cleaned tweet:")
                self.result_area.append(f"Original: {self.df_train['Tweet'].iloc[0]}")
                self.result_area.append(f"Cleaned: {self.df_train['Cleaned_Tweet'].iloc[0]}")
            else:
                self.result_area.append("Please load the data first!")
        elif 'Train Model' in operation:
            if self.df_train is not None and self.df_validation is not None:
                if self.X_train is None:
                    self.X_train, self.X_validation, self.y_train, self.y_validation = preprocess_data(self.df_train, self.df_validation)
                model_name = operation.split('(')[-1].strip(')')
                metrics = train_model(model_name, self.X_train, self.y_train, self.X_validation, self.y_validation)
                self.result_area.append(f"Model: {model_name}\n")
                self.result_area.append(metrics)
            else:
                self.result_area.append("Please load the data first!")
        else:
            self.result_area.append("Please select a valid operation!")

# Run the application
def main():
    app = QtWidgets.QApplication(sys.argv)
    main_window = SentimentAnalysisApp()
    main_window.setWindowTitle('Sentiment Analysis Tool')
    main_window.resize(800, 600)
    main_window.show()
    sys.exit(app.exec_())

# Start the application
main()
