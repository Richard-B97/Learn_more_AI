import transformers


def p():
    """
    .

            - a string, the *model id*
    """
    pass

if __name__ == "__main__":
    model = transformers.AutoModel.from_pretrained('bert-base-cased')
    print(model, type(model))
