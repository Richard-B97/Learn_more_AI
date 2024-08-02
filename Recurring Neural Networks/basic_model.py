import transformers
from pprint import pprint

def p():
    """
    .

            - a string, the *model id*
    """
    pass

if __name__ == "__main__":
    tokenizer = transformers.AutoTokenizer.from_pretrained("gpt2")
    text = "I love reading books"
    tokens = tokenizer(text)
    pprint(tokens) # {'input_ids': [40, 1842, 3555, 3835], 'attention_mask': [1, 1, 1, 1]}
    {
        'input_ids': [40, 1842, 3555, 3835], 
        'attention_mask': [1, 1, 1, 1]
    }
    print("tokens.data", tokens.data, type(tokens.data)) # tokens.data is the actual dictionary
    decoded_text = tokenizer.decode(tokens["input_ids"])
    print(decoded_text) # I love reading books
    
    
    #======================================================================
    text = "\nFrustrating tasks are always tedious to get through. Do you practice karate?"
    tokens = tokenizer(text)
    print("tokens.data: ", end="")
    pprint(tokens.data)
    decoded_text = tokenizer.decode(tokens["input_ids"])
    print(decoded_text)

    print("\ntokens:", tokens.tokens())
    print("\nword ids:", tokens.word_ids())

    altered_text = "\n Frustrating tasks are always tedious to get through . Do you practice karate ?"
    altered_text = altered_text.split(" ")
    word_ids = tokens.word_ids()
    print("\ncorresponding words: ", [altered_text[id] for id in word_ids])

    tokens_to_words = []
    for i, token in enumerate(tokens.tokens()):
        tokens_to_words.append({token : altered_text[word_ids[i]]})

    print("\ntokens_to_words:")
    pprint(tokens_to_words)
    for i in range(20):
        # Seems to be the "units" for the using the .word_ids() method on the BatchEncoding object
        # Returns None if it does not exist
        print(tokens.token_to_word(i))

    #==========================================================================
    tokenizer = transformers.AutoTokenizer.from_pretrained("microsoft/codebert-base")
    text = "I love reading books"
    tokens = tokenizer(text)
    print("\n\n=============================microsoft/codebert-base")
    pprint(tokens)
    print(f"decoded text: '{tokenizer.decode(tokens['input_ids'])}'")


    # model = transformers.AutoModel.from_pretrained('microsoft/codebert-base')
    # print(model, type(model))
