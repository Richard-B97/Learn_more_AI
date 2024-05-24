# Load the data from Kaggle

pip install kaggle          # propabbly needed for kaggle env var on line 10 
# pip install google-colab  # probably won't work for you
pip install pandas
# mkdir -p ./.kaggle        # don't bother with this
# cp kaggle.json ./.kaggle/ # or this

pip install scikit-learn

# the ones you ACTUALLY NEED
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip

