# Load the data from Kaggle

pip install kaggle

mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/

kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip

