import transformers
from pprint import pprint
from datasets import load_dataset

def p():
    """
    .

            - a string, the *model id*
    """
    pass

if __name__ == "__main__":
    # tokenizer = transformers.AutoTokenizer.from_pretrained("microsoft/codebert-base")

    dataset = load_dataset("yelp_review_full")
    sample = dataset["train"][100]
    print(sample)
    # model = transformers.AutoModel.from_pretrained('microsoft/codebert-base')
    # print(model, type(model))
    # print(model.get_input_embeddings())
