# API: Data

Small helpers to get your own data into a network. All of them work on
`NmTensor` tables (one row per example). Tensors they allocate belong to
`nm_lib`; free them with `nm_tensor_free`.

```c
NmStatus nm_data_load_csv(const char *path, char delimiter, NmTensor *out);
NmStatus nm_data_columns(const NmTensor *table, size_t first, size_t count,
                         NmTensor *out);
NmStatus nm_data_one_hot(const NmTensor *labels, size_t classes, NmTensor *out);
NmStatus nm_data_standardize(NmTensor *data, float *mean, float *std);
NmStatus nm_data_standardize_with(NmTensor *data, const float *mean,
                                  const float *std);
NmStatus nm_data_shuffle(NmTensor *x, NmTensor *y, uint64_t seed);
```

## CSV

`nm_data_load_csv` reads a file of numbers into a `rows x columns` table.

- `delimiter` `0` picks `,`, `;` or tab from the first line.
- A first line that is not all numbers is the header and is skipped.
- Blank lines and lines starting with `#` are skipped; values may be wrapped
  in double quotes; `\r\n` line ends work.
- Every row needs the same number of values. Errors name the line and the
  column, e.g. `line 7 column 3 is not a number`.
- Text columns (category names) are not supported: encode them as numbers
  first.

## Typical preparation

```c
NmTensor table, x, labels, y;
if (nm_data_load_csv("iris.csv", 0, &table) != NM_STATUS_OK) {
  fprintf(stderr, "%s\n", nm_last_error());
  return 1;
}
nm_data_columns(&table, 0, 4, &x);        /* features */
nm_data_columns(&table, 4, 1, &labels);   /* class 0, 1, 2 */
nm_data_one_hot(&labels, 0, &y);          /* -> 3 columns */
nm_data_shuffle(&x, &y, 42);              /* files are often sorted */

float mean[4], std[4];
nm_data_standardize(&x, mean, std);       /* keep mean/std for new data */
/* later: nm_data_standardize_with(&x_new, mean, std); */
```

- Shuffle before `fit` when the file is sorted by class or time:
  `validation_split` holds out the **last** rows.
- Standardize with the statistics of the training rows and apply the same
  `mean`/`std` to validation, test and production inputs. Constant columns get
  `std = 1`.
- `nm_data_one_hot` expects one class index per row (`0, 1, 2, ...`);
  `classes = 0` takes the largest label plus one.
