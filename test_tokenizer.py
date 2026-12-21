from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file("smollm2-135m/tokenizer.json")


sentences = [
    "The developer is coding.",
    "Ẹ káàbọ̀ sí Nàìjíríà.",
    "Bawo ni? Mo wa daadaa.",
    "Kedu ka i mere?",
    "Sannu, ya kake?",
    "How far? I dey come.",
    "Nous allons construire quelque chose.",
]

compiled = tokenizer.compile()
