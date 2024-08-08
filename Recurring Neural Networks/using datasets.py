import datasets
from pprint import pprint

d1 = datasets.load_dataset("yelp_review_full", split="test")
print(f'{d1 = }', end="\n\n") # shorthand for f'd1 = {d1}'
print(f'{d1.column_names = }', end="\n\n")
print(f'{d1.features = }', end="\n\n")


# likely a "list" of Dataset objects
# Returns a DatasetDict which cannot access 
d2 = datasets.load_dataset("yelp_review_full")
print("\n============ Non-split DatasetDict ======================")
print(f'{d2 = }', end="\n\n")
print(f'{d2.column_names = }', end="\n\n")
print(f'{d2["test"] = }', end="\n\n")
print(f'{d2["test"].features = }', end="\n\n")

if d1.features == d2["test"].features:
    print("\nThe objects are able to be read as equivalent\n") # this is true
elif str(d1.features) == str(d2["test"].features):
    print("\nThe values are the same as far as the surface level things\n")
else:
    print("\nEquivalence cannot be determined (within the class)\n")

# trying to see if the order matters here
pprint(d2["train"]["text"][:5])
pprint(d2["train"][:5]["text"])
if d2["train"]["text"][:5] == d2["train"][:5]["text"]:
    print('\nd2["train"]["text"][:5] and d2["train"][:5]["text"] are equivalent')
else:
    print("\nThey are not equal")

print(d1.shuffle(seed=42))