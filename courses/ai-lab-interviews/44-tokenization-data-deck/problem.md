# Deck: Tokenization, Data, and Evaluation

Twenty-four cards on modules 18 and 37. Try to answer aloud before you flip the card.

- **For tokenization cards, give a concrete split.** "`strawberry` becomes two or three tokens" explains letter-counting better than "models struggle with characters".
- **For data cards, say what goes wrong without the step.** Skip deduplication and the model memorizes repeated text. Skip the packing mask and unrelated documents attend to each other.
- **For evaluation cards, say what you would do.** "I would test on questions written after the training cutoff" is stronger than "contamination is a concern".

These cards help most in **experiment-design** interviews. If someone asks how you would find out whether a change helps, raise contamination, prompt format and per-category results yourself.
