import transformers
from pprint import pprint
from datasets import load_dataset

def p():
    """
    .

            - a string, the *model id*
    """
    pass

def tokenize_function(examples):
    tokenizer = transformers.AutoTokenizer.from_pretrained("microsoft/codebert-base")
    return tokenizer(examples["text"], max_length=128, truncation=True, padding="max_length")


if __name__ == "__main__":
    model_name = "microsoft/codebert-base"
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
    model = transformers.AutoModel.from_pretrained(model_name)
    dataset = load_dataset("yelp_review_full")
    sample = dataset["train"].select(range(10))

    tokenized_datasets = sample.map(tokenize_function, batched=True)

    batch_sentences = [
    "But what breakfast?",
    "Don't think breakfast, Pip.",
    "What?",
    ]
    batch_sentences = [r'''public class GoodbyeWorld{
    public static void main(String[] args){
        System.out.println("Goodbye world");
        System.out.println("\nProgram is done executing");
    }
}
''',
r'''/**
 * Manages a pool of reusable resource resolvers and injects them into tasks
 */
@SuppressWarnings("squid:S1192")
class ActionManagerImpl extends CancelHandler implements ActionManager, Serializable {
    @Override
    public String getName() {
        return name;
    }

    @Override
    public int getAddedCount() {
        return tasksAdded.get();
    }
}'''
    ]
    
    
    # "pt" fot PyTorch and "tf" for TensorFlow
    encoded_inputs = tokenizer(batch_sentences, truncation=True, padding=True, return_tensors="pt")
    pprint(encoded_inputs)
    pprint([tokenizer.decode(inp) for inp in encoded_inputs["input_ids"]])

    # training_args = transformers.TrainingArguments(output_dir="test_trainer")
    print(tokenized_datasets)
    '''data = [
            {"code": "lime", "label": 1},
            {"code": "rabbit", "label": 0},
            {"code": "cherry", "label": 1},
            {"code": "grape", "label": 1},
            {"code": "coconut", "label": 1},
            {"code": "orange", "label": 1},
            {"code": "cranberry", "label": 1},
            {"code": "lemon", "label": 1},
            {"code": "watermelon", "label": 1},
            {"code": "pomegranate", "label": 1},
            {"code": "lion", "label": 0},
            {"code": "grapefruit", "label": 1},
            {"code": "fig", "label": 1},
            {"code": "elephant", "label": 0},
            {"code": "kangaroo", "label": 0},
            {"code": "dragon fruit", "label": 1},
            {"code": "strawberry", "label": 1},
            {"code": "pineapple", "label": 1},
            {"code": "tiger", "label": 0},
            {"code": "giraffe", "label": 0},
            {"code": "apple", "label": 1},
            {"code": "pear", "label": 1},
            {"code": "hippopotamus", "label": 0},
            {"code": "plum", "label": 1},
            {"code": "blueberry", "label": 1},
            {"code": "raspberry", "label": 1},
            {"code": "fox", "label": 0},
            {"code": "melon", "label": 1},
            {"code": "nectarine", "label": 1},
            {"code": "dog", "label": 0},
            {"code": "peach", "label": 1},
            {"code": "kiwi", "label": 1},
            {"code": "apricot", "label": 1},
            {"code": "blackberry", "label": 1},
            {"code": "monkey", "label": 0},
            {"code": "tangerine", "label": 1},
            {"code": "passion fruit", "label": 1},
            {"code": "zebra", "label": 0},
            {"code": "mango", "label": 1},
            {"code": "cat", "label": 0},
            {"code": "wolf", "label": 0},
            {"code": "guava", "label": 1},
            {"code": "banana", "label": 1},
            {"code": "bear", "label": 0},
            {"code": "panda", "label": 0}
    ][:20]
    '''
    
    # trying out the pipeline function for text generation
    generator = transformers.pipeline("text-generation", model=model_name)
    # results = generator(batch_sentences[0][:-76], max_length=60, num_return_sequences=2)
    # print(results)
