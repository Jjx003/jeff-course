# Tips: Query Planner

- **Tokenization strategy** — replace commas with spaces (`std::replace`), then use
  `std::istringstream` to split on whitespace.  You get a clean `vector<string>` of
  tokens with zero pointer arithmetic.

- **Multi-char operators** — with whitespace splitting there is nothing extra to do:
  `salary >= 80000` arrives as three tokens, `salary`, `>=` and `80000`, and the operator
  token is one of `=`, `<`, `>`, `<=`, `>=`, which you can compare as whole strings. Only a
  character-by-character tokenizer has to peek at the character after `<` or `>`; in
  exchange it also handles `salary>=80000` written without spaces, which whitespace
  splitting turns into one token. The lab's queries always have the spaces.

- **Case-insensitive keywords** — convert each token to uppercase before comparing to
  `"SELECT"`, `"FROM"`, `"WHERE"`.  Column names and table names remain as-is.

- **`Projector` owns its buffer** — keep a `std::vector<int64_t> buf_` member in
  `Projector`.  Each call to `Next()` fills `buf_` from the child row and returns
  `&buf_`.  Do not return a pointer to a local variable.

- **`InMemorySeqScan` cursor** — use a `size_t index_` member initialized to 0 in
  `Init()`.  `Next()` advances the cursor and skips rows that fail the filter.

- **Blank line after each query** — the `Execute` function should print `"\n"` after
  printing all rows, giving the empty line separator shown in the expected output.

- **`std::string_view` for tokenization** — if you want zero-copy tokenization,
  `string_view` lets you slice into the original SQL string.  For this problem size it
  does not matter, but it is a good habit.

- **Keep the planner thin** — `BuildPlan` should do nothing clever: resolve indices,
  construct two executor objects, wire them together.  All the complexity lives in
  `ParseSQL`.
