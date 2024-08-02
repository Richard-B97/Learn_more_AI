import transformers
from pprint import pprint

def p():
    """
    .

            - a string, the *model id*
    """
    pass

if __name__ == "__main__":
    tokenizer = transformers.AutoTokenizer.from_pretrained("microsoft/codebert-base")
    print("microsoft/codebert-base")
    text = r"""public class GoodbyeWorld{
    public static void main(String[] args){
        System.out.println("Goodbye world");
        System.out.println("\nProgram is done executing");
    }
}	
"""
    # text = "System.out.println(\"Goodbye world\");"
    tokens = tokenizer(text)
    print(tokens)
    print(f"decoded text: '{tokenizer.decode(tokens['input_ids'])}'")

    print("\ntokens:", tokens.tokens())
    print("\nword ids:", tokens.word_ids())

    altered_text = r"""public class GoodbyeWorld {
    public static void main ( String [] args ){
        System . out . println (" Goodbye world ");
        System . out . println (" \ n Program is done executing ");
    }
}	
"""
    # altered_text = "System . out . println (\" Goodbye world \");"
    altered_text = altered_text.split(" ")
    word_ids = tokens.word_ids()[1:-1] # ignoring the <s and </s> markers
    print("\ncorresponding words: ", [altered_text[id] for id in word_ids[1:-1]])

    # In CodeBERT's tokenization, spaces are likely used for splitting 
    # but are still stored as part of the code as the token "Ġ": 1437
    # the below code is buggy
    tokens_to_words = []
    for i, token in enumerate(tokens.tokens()[1:-1]): # ignoring the <s and </s> markers
        if token  == "Ċ":
            tokens_to_words.append({token : "\n"})
        elif token  == "Ġ":
            tokens_to_words.append({token : " "})
        elif token == "ĉ":
            tokens_to_words.append({token : "\t"})
        else:
            tokens_to_words.append({token : altered_text[word_ids[i]]})
    print("\ntokens to words:")
    pprint(tokens_to_words)

    
    # model = transformers.AutoModel.from_pretrained('microsoft/codebert-base')
    # print(model, type(model))
