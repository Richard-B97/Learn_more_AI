import transformers
import json
import logging
import numpy as np
import random
import evaluate
import evaluate.loading
from torch.utils.data import DataLoader
from pprint import pprint
from datasets import load_dataset, Dataset, DatasetDict

def p():
    """
    .

            - a string, the *model id*
    """
    pass

def tokenize_function(examples):
    tokenizer = transformers.AutoTokenizer.from_pretrained("microsoft/codebert-base")
    return tokenizer(examples["text"], truncation=True, padding="max_length") #, max_length=128)

def simple_randomize_order(dataset: list):
    """
    Rearranges a given list

    :params dataset: A list
    :returns: A rearranged list. The original becomes empty at the end
    """
    rearranged_list = list()
    
    while dataset:
        i = random.randrange(0, len(dataset))
        rearranged_list.append(dataset[i])
        dataset.pop(i)
    
    return rearranged_list

def compute_metrics(eval_pred, metric: str = "accuracy"):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    metric: evaluate.loading.EvaluationModule = evaluate.load(metric)
    
    return metric.compute(predictions=predictions, references=labels)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logging.info("Process has started...")
    model_name = "microsoft/codebert-base"
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
    model = transformers.AutoModel.from_pretrained(model_name, num_labels=2)
    """# model2 = transformers.AutoModelForSequenceClassification.from_pretrained(, num_labels=2)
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


    training_args = transformers.TrainingArguments(output_dir="test_trainer")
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
    
    metric = evaluate.load("accuracy")
    
    # trying out the pipeline function for text generation
    generator = transformers.pipeline("text-generation", model=model_name)
    # results = generator(batch_sentences[0][:-76], max_length=60, num_return_sequences=2)
    # print(results)"""

    # Load the dataset
    with open("Recurring Neural Networks/sample.json") as in_json:
        data_from_json: list[dict] = json.load(in_json)
        # shuffle the resulting list
        data_from_json = simple_randomize_order(data_from_json)

    # Convert to Dataset objects
    train_dataset = Dataset.from_dict({"text": [d["text"] for d in data_from_json[:30]], "label": [d["label"] for d in data_from_json[:76]]})
    validation_dataset = Dataset.from_dict({"text": [d["text"] for d in data_from_json[31:]], "label": [d["label"] for d in data_from_json[76:]]})

    # Create DatasetDict
    dataset = DatasetDict({
        "train": train_dataset.shuffle(seed=43),
        "validation": validation_dataset.shuffle(seed=43)
    })

    # Print the dataset dictionary
    print(dataset)


    # "label" meaning: 0 is "buggy", 1 is "non-buggy"
    # Print the first training example
    print(dataset["train"][0])
    print(dataset["train"].features)
    print(dataset["train"].data)
    
    # Print the first validation example
    print()
    print(dataset["validation"][0])
    print(dataset["validation"].features)
    print(dataset["validation"].data)
    
    tokenized_datasets = dataset.map(tokenize_function, batched=True)
    try:
        with open("Recurring Neural Networks/results.log", "w") as results:
            pprint(tokenized_datasets["train"][0], stream=results)
    except:
        logging.error("An unexpected error occurred\n")
    

    # ISSUE: Raises an error
    data_collator = transformers.DataCollatorWithPadding(tokenizer=tokenizer)

    train_dataloader = DataLoader(train_dataset, shuffle=True, batch_size=8, collate_fn=data_collator)
    

    training_args = transformers.TrainingArguments(
        output_dir="Recurring Neural Networks/results",  # output directory
        num_train_epochs=3,                              # number of training epochs
        per_device_train_batch_size=8,                   # batch size for training
        per_device_eval_batch_size=8,                    # batch size for evaluation
        warmup_steps=500,                                # number of warmup steps for learning rate scheduler
        weight_decay=0.01,                               # strength of weight decay
        logging_dir="Recurring Neural Networks/logs",    # directory for storing logs
        logging_steps=10,
        learning_rate=1e-05
    )


    trainer = transformers.Trainer(
        model=model,                         # the instantiated Transformers model to be trained
        args=training_args,                  # training arguments, defined above
        data_collator=data_collator,         # the data collator
        train_dataset=train_dataset,         # training dataset
    )

    # Training...
    trainer.train()

    

    
    logging.info("Process executed successfully")
