import transformers
import json
import logging
import numpy as np
import random
import evaluate
from evaluate.loading import EvaluationModule
from torch.utils.data import DataLoader
from pprint import pprint
from datasets import load_dataset, Dataset, DatasetDict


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
    metric: EvaluationModule = evaluate.load(metric)
    
    return metric.compute(predictions=predictions, references=labels)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logging.info("Process has started...")
    model_name = "microsoft/codebert-base"
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    # Load the dataset
    with open("Recurring Neural Networks/sample.json") as in_json:
        dataset_list: list[dict] = json.load(in_json)
        # shuffle the resulting list
        dataset_list = simple_randomize_order(dataset_list)

    # Convert to Dataset objects
    train_dataset = Dataset.from_dict({"text": [d["text"] for d in dataset_list[:76]], "label": [d["label"] for d in dataset_list[:76]]})
    validation_dataset = Dataset.from_dict({"text": [d["text"] for d in dataset_list[76:]], "label": [d["label"] for d in dataset_list[76:]]})

    # Create DatasetDict
    dataset = DatasetDict({
        "train": train_dataset.shuffle(seed=43),
        "validation": validation_dataset.shuffle(seed=43)
    })

    # Print the dataset dictionary
    print(dataset)
    
    tokenized_datasets = dataset.map(tokenize_function, batched=True)
    
    # assign the dataset with the input_ids and attention_mask
    train_dataset = tokenized_datasets["train"]
    validation_dataset = tokenized_datasets["validation"]
    
    
    # "label" meaning: 0 is "buggy", 1 is "non-buggy"
    # Print the first training example
    print(train_dataset[0])
    print(train_dataset.features)
    
    # Print the first validation example
    print()
    print(validation_dataset[0])
    print(validation_dataset.features)

    try:
        with open("Recurring Neural Networks/results.log", "w") as results:
            pprint(tokenized_datasets["train"][0], stream=results)
            print("\n\n============================================================\n\n")
            print("\n\n============================================================\n\n", file=results)
            print(train_dataset, file=results)
            print(train_dataset[0], file=results)
    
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
            eval_dataset=validation_dataset,     # evaluation dataset
            compute_metrics=compute_metrics      # function to compute metrics
        )

        # Training...
        trainer.train()
    except Exception as msg:
        logging.error(f"An unexpected error occurred\n\t{msg}\n")
        exit()
    
    logging.info("Process executed successfully")
