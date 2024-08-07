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

    data = [
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = null; System.out.println(str.length()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"hello\"; System.out.println(str.length()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { Integer number = null; System.out.println(number.toString()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { Integer number = 10; System.out.println(number.toString()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { List<String> list = null; System.out.println(list.size()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { List<String> list = new ArrayList<>(); System.out.println(list.size()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { Map<String, String> map = new HashMap<>(); map.put(\"key\", null); System.out.println(map.get(\"key\".length())); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { Map<String, String> map = new HashMap<>(); map.put(\"key\", \"value\"); System.out.println(map.get(\"key\")); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String[] arr = null; System.out.println(arr[0]); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String[] arr = new String[] {\"hello\"}; System.out.println(arr[0]); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = null; if (str.equals(\"test\")) { System.out.println(\"Match\"); } } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"test\"; if (str.equals(\"test\")) { System.out.println(\"Match\"); } } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { StringBuilder sb = null; sb.append(\"hello\"); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { StringBuilder sb = new StringBuilder(); sb.append(\"hello\"); System.out.println(sb.toString()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { Person person = null; System.out.println(person.getName()); } } class Person { String getName() { return \"Name\"; } }",
        "non-buggy": "public class Main { public static void main(String[] args) { Person person = new Person(); System.out.println(person.getName()); } } class Person { String getName() { return \"Name\"; } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { List<String> list = new ArrayList<>(); list.add(null); System.out.println(list.get(0).toUpperCase()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { List<String> list = new ArrayList<>(); list.add(\"test\"); System.out.println(list.get(0).toUpperCase()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String[] arr = new String[1]; arr[0] = null; System.out.println(arr[0].length()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String[] arr = new String[1]; arr[0] = \"hello\"; System.out.println(arr[0].length()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = null; System.out.println(str.toUpperCase()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"hello\"; System.out.println(str.toUpperCase()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { Object obj = null; System.out.println(obj.toString()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { Object obj = new Object(); System.out.println(obj.toString()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = null; if (str != null && str.startsWith(\"A\")) { System.out.println(\"Starts with A\"); } } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"Apple\"; if (str != null && str.startsWith(\"A\")) { System.out.println(\"Starts with A\"); } } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { Map<String, Integer> map = null; System.out.println(map.get(\"key\")); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { Map<String, Integer> map = new HashMap<>(); map.put(\"key\", 1); System.out.println(map.get(\"key\")); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { int[] arr = null; System.out.println(arr.length); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { int[] arr = new int[5]; System.out.println(arr.length); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = \"hello\"; str = null; System.out.println(str.charAt(0)); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"hello\"; System.out.println(str.charAt(0)); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = null; System.out.println(str.indexOf('a')); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"example\"; System.out.println(str.indexOf('a')); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { List<String> list = new ArrayList<>(); System.out.println(list.get(0).length()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { List<String> list = new ArrayList<>(); list.add(\"test\"); System.out.println(list.get(0).length()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = null; System.out.println(str.concat(\"world\")); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"hello\"; System.out.println(str.concat(\" world\")); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = null; System.out.println(str.split(\" \")[0]); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"hello world\"; System.out.println(str.split(\" \")[0]); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { List<String> list = null; System.out.println(list.isEmpty()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { List<String> list = new ArrayList<>(); System.out.println(list.isEmpty()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = null; str.toLowerCase(); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"HELLO\"; System.out.println(str.toLowerCase()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { Integer[] arr = null; System.out.println(arr[0]); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { Integer[] arr = new Integer[] {1}; System.out.println(arr[0]); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = \"text\"; str = null; System.out.println(str.equals(\"other\")); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"text\"; System.out.println(str.equals(\"other\")); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { Map<String, List<String>> map = new HashMap<>(); System.out.println(map.get(\"key\").size()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { Map<String, List<String>> map = new HashMap<>(); map.put(\"key\", new ArrayList<>()); System.out.println(map.get(\"key\").size()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = \"test\"; str = null; System.out.println(str.length()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"test\"; System.out.println(str.length()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { List<String> list = new ArrayList<>(); list.add(null); System.out.println(list.get(0).length()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { List<String> list = new ArrayList<>(); list.add(\"value\"); System.out.println(list.get(0).length()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { Integer[] array = new Integer[1]; System.out.println(array[0].intValue()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { Integer[] array = new Integer[1]; array[0] = 10; System.out.println(array[0].intValue()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { List<String> list = null; list.add(\"test\"); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { List<String> list = new ArrayList<>(); list.add(\"test\"); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = null; System.out.println(str.trim()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \" hello \"; System.out.println(str.trim()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { Map<String, String> map = new HashMap<>(); map.put(\"key\", null); String value = map.get(\"key\"); System.out.println(value.length()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { Map<String, String> map = new HashMap<>(); map.put(\"key\", \"value\"); String value = map.get(\"key\"); System.out.println(value.length()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = null; System.out.println(str.substring(0, 1)); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"hello\"; System.out.println(str.substring(0, 1)); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String[] arr = null; System.out.println(arr.length); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String[] arr = new String[] {\"item1\"}; System.out.println(arr.length); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { StringBuilder sb = null; sb.append(\"append\"); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { StringBuilder sb = new StringBuilder(); sb.append(\"append\"); System.out.println(sb.toString()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { Person person = new Person(); person.setAddress(null); System.out.println(person.getAddress().getCity()); } } class Person { private Address address; Address getAddress() { return address; } void setAddress(Address address) { this.address = address; } } class Address { String getCity() { return \"City\"; } }",
        "non-buggy": "public class Main { public static void main(String[] args) { Person person = new Person(); Address address = new Address(); person.setAddress(address); System.out.println(person.getAddress().getCity()); } } class Person { private Address address; Address getAddress() { return address; } void setAddress(Address address) { this.address = address; } } class Address { String getCity() { return \"City\"; } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = null; System.out.println(str.contains(\"test\")); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"test string\"; System.out.println(str.contains(\"test\")); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { Person person = null; System.out.println(person.getAddress().getCity()); } } class Person { Address getAddress() { return new Address(); } } class Address { String getCity() { return \"City\"; } }",
        "non-buggy": "public class Main { public static void main(String[] args) { Person person = new Person(); System.out.println(person.getAddress().getCity()); } } class Person { Address getAddress() { return new Address(); } } class Address { String getCity() { return \"City\"; } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { List<String> list = new ArrayList<>(); list.add(null); for (String s : list) { System.out.println(s.length()); } } }",
        "non-buggy": "public class Main { public static void main(String[] args) { List<String> list = new ArrayList<>(); list.add(\"item\"); for (String s : list) { System.out.println(s.length()); } } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { Map<String, String> map = new HashMap<>(); map.put(\"key\", \"value\"); System.out.println(map.get(\"key\").toUpperCase().length()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { Map<String, String> map = new HashMap<>(); map.put(\"key\", \"value\"); String value = map.get(\"key\"); if (value != null) { System.out.println(value.toUpperCase().length()); } } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { Person person = new Person(); System.out.println(person.getName().toUpperCase()); } } class Person { String getName() { return null; } }",
        "non-buggy": "public class Main { public static void main(String[] args) { Person person = new Person(); String name = person.getName(); if (name != null) { System.out.println(name.toUpperCase()); } else { System.out.println(\"No name\"); } } } class Person { String getName() { return \"John\"; } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = null; System.out.println(str.substring(0, 5)); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"hello world\"; System.out.println(str.substring(0, 5)); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { List<String> list = null; list.add(\"item\"); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { List<String> list = new ArrayList<>(); list.add(\"item\"); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { Integer number = null; System.out.println(number.compareTo(10)); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { Integer number = 5; System.out.println(number.compareTo(10)); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = null; System.out.println(str.toCharArray()[0]); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"hello\"; System.out.println(str.toCharArray()[0]); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { List<String> list = new ArrayList<>(); System.out.println(list.get(0).length()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { List<String> list = new ArrayList<>(); list.add(\"item\"); System.out.println(list.get(0).length()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = null; System.out.println(str.replace(\"a\", \"b\")); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"apple\"; System.out.println(str.replace(\"a\", \"b\")); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { Person person = null; System.out.println(person.getAge()); } } class Person { int getAge() { return 30; } }",
        "non-buggy": "public class Main { public static void main(String[] args) { Person person = new Person(); System.out.println(person.getAge()); } } class Person { int getAge() { return 30; } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = null; System.out.println(str.equalsIgnoreCase(\"test\")); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"TEST\"; System.out.println(str.equalsIgnoreCase(\"test\")); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { Integer num = null; System.out.println(num + 10); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { Integer num = 5; System.out.println(num + 10); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = \"example\"; str = null; System.out.println(str.startsWith(\"ex\")); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"example\"; System.out.println(str.startsWith(\"ex\")); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { List<String> list = new ArrayList<>(); System.out.println(list.get(1).length()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { List<String> list = new ArrayList<>(); list.add(\"item\"); System.out.println(list.get(0).length()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = \"test\"; str = null; System.out.println(str.hashCode()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"test\"; System.out.println(str.hashCode()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = null; System.out.println(str.substring(0)); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"hello\"; System.out.println(str.substring(0)); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { List<String> list = new ArrayList<>(); list.add(null); list.remove(null); System.out.println(list.get(0).length()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { List<String> list = new ArrayList<>(); list.add(\"item\"); list.remove(\"item\"); System.out.println(list.isEmpty()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { Integer num = null; System.out.println(num.doubleValue()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { Integer num = 10; System.out.println(num.doubleValue()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = null; System.out.println(str.split(\" \")[0]); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"split example\"; System.out.println(str.split(\" \")[0]); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = null; System.out.println(str.compareTo(\"test\")); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"test\"; System.out.println(str.compareTo(\"test\")); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = null; System.out.println(str.isEmpty()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"\"; System.out.println(str.isEmpty()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { Map<String, Integer> map = new HashMap<>(); map.put(\"key\", null); System.out.println(map.get(\"key\").intValue()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { Map<String, Integer> map = new HashMap<>(); map.put(\"key\", 5); System.out.println(map.get(\"key\").intValue()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = \"hello\"; str = null; System.out.println(str.concat(\" world\")); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"hello\"; System.out.println(str.concat(\" world\")); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { List<String> list = new ArrayList<>(); list.add(null); list.add(\"item\"); System.out.println(list.get(0).length()); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { List<String> list = new ArrayList<>(); list.add(\"item\"); System.out.println(list.get(0).length()); } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { Person person = new Person(); System.out.println(person.getAddress().getStreet().length()); } } class Person { Address getAddress() { return new Address(); } } class Address { String getStreet() { return null; } }",
        "non-buggy": "public class Main { public static void main(String[] args) { Person person = new Person(); Address address = person.getAddress(); if (address.getStreet() != null) { System.out.println(address.getStreet().length()); } else { System.out.println(\"Street is null\"); } } } class Person { Address getAddress() { return new Address(); } } class Address { String getStreet() { return \"123 Main St\"; } }"
    },
    {
        "buggy": "public class Main { public static void main(String[] args) { String str = null; System.out.println(str.matches(\"regex\")); } }",
        "non-buggy": "public class Main { public static void main(String[] args) { String str = \"text\"; System.out.println(str.matches(\"t.*\")); } }"
    }
    ]
    print(f"data has {len(data)} items")
    i = 0
    while i < len(data):
        if data[i] in data[i+1:]:
            data.pop(0)
        i += 1
    
    # NOTE: I manually ermoved the duplucates
    data = simple_randomize_order(data) # shuffles around the things
    print(f"data has {len(data)} items")
    
    # train_data = data[:30]
    # test_data = data[31:]
    
    # Load the dataset
    with open("Recurring Neural Networks/sample.json") as in_json:
        data_from_json = json.load(in_json)

    # Convert to Dataset objects
    train_dataset = Dataset.from_dict({"text": [d["text"] for d in data_from_json[:30]], "label": [d["label"] for d in data_from_json[:30]]})
    validation_dataset = Dataset.from_dict({"text": [d["text"] for d in data_from_json[31:]], "label": [d["label"] for d in data_from_json[31:]]})

    # Create DatasetDict
    dataset = DatasetDict({
        "train": train_dataset,
        "validation": validation_dataset
    })

    # Print the dataset dictionary
    print(dataset)


    # 0 is "buggy", 1 is "non-buggy"
    # Print the first example
    print(dataset["train"][0])
    print(dataset["train"].features)
    print(dataset["train"].data)
    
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
    
    print(transformers.__version__)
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
