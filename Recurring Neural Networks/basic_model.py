import transformers
from pprint import pprint

def p():
    """
    .

            - a string, the *model id*
    """
    pass

if __name__ == "__main__":
    # model = transformers.AutoModel.from_pretrained('bert-base-cased')
    # print(model, type(model))
    tokenizer = transformers.AutoTokenizer.from_pretrained("gpt2")
    text = "Frustrating tasks are always tedious to get through. Do you practice karate?"
    tokens = tokenizer(text)
    pprint(tokens) # {'input_ids': [40, 1842, 3555, 3835], 'attention_mask': [1, 1, 1, 1]}
    {
        'input_ids': [40, 1842, 3555, 3835], 
        'attention_mask': [1, 1, 1, 1]
    }
    print(tokens.data, type(tokens.data)) # tokens.data is the actual dictionary
    decoded_text = tokenizer.decode(tokens["input_ids"])
    print(decoded_text) # I love reading books
    
    
    #======================================================================
    text = "\nFrustrating tasks are always tedious to get through. Do you practice karate?"
    tokens = tokenizer(text)
    pprint(tokens.data)
    decoded_text = tokenizer.decode(tokens["input_ids"])
    print(decoded_text)

    print(tokens.tokens())

    pass
