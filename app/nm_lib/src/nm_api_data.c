/*
 * Copyright (c) 2026 @tragisch <https://github.com/tragisch>
 * SPDX-License-Identifier: MIT
 *
 * This file is part of a project licensed under the MIT License.
 * See the LICENSE file in the root directory for details.
 */

/* Data helpers of nm_api.h: CSV loading, column selection, one-hot labels,
 * standardization and shuffling. Plain C, no engine involved. */
/* strtof_l and newlocale: GNU extensions on glibc, xlocale on Apple. */
#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "nm_api_internal.h"
#include <errno.h>
#include <locale.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__APPLE__)
#include <xlocale.h>
#endif

#define set_error nm_api_set_error

/* ---- CSV ---------------------------------------------------------------- */

static char *read_text(const char *path, size_t *size) {
  FILE *f = fopen(path, "rb");
  if (!f)
    return NULL;
  char *text = NULL;
  long length = -1;
  if (fseek(f, 0, SEEK_END) == 0)
    length = ftell(f);
  if (length >= 0 && fseek(f, 0, SEEK_SET) == 0) {
    text = malloc((size_t)length + 1);
    if (text && fread(text, 1, (size_t)length, f) != (size_t)length) {
      free(text);
      text = NULL;
    }
  }
  fclose(f);
  if (text) {
    text[length] = '\0';
    *size = (size_t)length;
    if (*size >= 3 && memcmp(text, "\xEF\xBB\xBF", 3) == 0) { /* UTF-8 BOM */
      memmove(text, text + 3, *size - 2);
      *size -= 3;
    }
  }
  return text;
}

/* Next line of `text` from *pos, without its line break; NULL at the end. The
 * line is terminated in place. */
static char *next_line(char *text, size_t size, size_t *pos) {
  if (*pos >= size)
    return NULL;
  char *line = text + *pos;
  char *end = memchr(line, '\n', size - *pos);
  if (end) {
    *end = '\0';
    *pos = (size_t)(end - text) + 1;
  } else {
    *pos = size;
  }
  size_t len = strlen(line);
  if (len && line[len - 1] == '\r')
    line[len - 1] = '\0';
  return line;
}

static bool blank_or_comment(const char *line) {
  while (*line == ' ' || *line == '\t')
    ++line;
  return *line == '\0' || *line == '#';
}

static char detect_delimiter(const char *line) {
  const char candidates[] = {',', ';', '\t'};
  char best = ',';
  size_t best_count = 0;
  for (size_t c = 0; c < sizeof(candidates); ++c) {
    size_t count = 0;
    for (const char *p = line; *p; ++p)
      count += *p == candidates[c];
    if (count > best_count) {
      best = candidates[c];
      best_count = count;
    }
  }
  return best;
}

static size_t count_fields(const char *line, char delimiter) {
  size_t n = 1;
  for (const char *p = line; *p; ++p)
    n += *p == delimiter;
  return n;
}

/* Numbers are read in the C locale, whatever locale the program set: "1.5"
 * stays 1.5 under de_DE. */
static locale_t g_c_locale;
static pthread_once_t g_c_locale_once = PTHREAD_ONCE_INIT;
static void make_c_locale(void) {
  g_c_locale = newlocale(LC_ALL_MASK, "C", (locale_t)0);
}

/* Trims blanks and one pair of double quotes from [*begin, *end). */
static void trim_field(const char **begin, const char **end) {
  while (*begin < *end && (**begin == ' ' || **begin == '\t'))
    ++*begin;
  while (*end > *begin && ((*end)[-1] == ' ' || (*end)[-1] == '\t'))
    --*end;
  if (*end - *begin >= 2 && **begin == '"' && (*end)[-1] == '"') {
    ++*begin;
    --*end;
  }
}

/* Parses one field [begin, end) as a finite decimal float. */
static bool parse_field(const char *begin, const char *end, float *out) {
  trim_field(&begin, &end);
  char buffer[128];
  size_t len = (size_t)(end - begin);
  if (len == 0 || len >= sizeof(buffer) || memchr(begin, 'x', len) ||
      memchr(begin, 'X', len))
    return false; /* empty, absurdly long, or hexadecimal */
  memcpy(buffer, begin, len);
  buffer[len] = '\0';
  pthread_once(&g_c_locale_once, make_c_locale);
  char *stop = NULL;
  errno = 0;
  float value = g_c_locale ? strtof_l(buffer, &stop, g_c_locale)
                           : strtof(buffer, &stop);
  /* ERANGE on underflow still gives a usable 0 or subnormal; on overflow the
   * value is infinite and rejected with nan and inf below. */
  if (stop != buffer + len || !isfinite(value))
    return false;
  *out = value;
  return true;
}

/* Whether a field starts like a number (a header field does not). */
static bool looks_numeric(const char *begin, const char *end) {
  trim_field(&begin, &end);
  return begin < end && (strchr("0123456789+-.", *begin) != NULL);
}

/* A first line is a header when at least one field does not start like a
 * number; a numeric-looking line that does not parse is an error. */
static bool is_header(const char *line, char delimiter) {
  const char *start = line;
  for (;;) {
    const char *end = strchr(start, delimiter);
    if (!end)
      end = start + strlen(start);
    if (!looks_numeric(start, end))
      return true;
    if (!*end)
      return false;
    start = end + 1;
  }
}

/* Parses all fields of a line into row[0 .. cols). On failure *bad_col is the
 * 1-based column that failed. */
static bool parse_row(const char *line, char delimiter, size_t cols,
                      float *row, size_t *bad_col) {
  const char *start = line;
  for (size_t c = 0; c < cols; ++c) {
    const char *end = strchr(start, delimiter);
    if (!end)
      end = start + strlen(start);
    if (!parse_field(start, end, &row[c])) {
      *bad_col = c + 1;
      return false;
    }
    start = *end ? end + 1 : end;
  }
  return true;
}

NmStatus nm_data_load_csv(const char *path, char delimiter, NmTensor *out) {
  if (!path || !out) {
    set_error("nm_data_load_csv: path and out must not be NULL");
    return NM_STATUS_INVALID_ARGUMENT;
  }
  *out = (NmTensor){0};
  size_t size = 0;
  char *text = read_text(path, &size);
  if (!text) {
    set_error("nm_data_load_csv: cannot read %s: %s", path, strerror(errno));
    return NM_STATUS_IO_ERROR;
  }

  /* First pass: delimiter, header, columns and rows. */
  size_t pos = 0;
  size_t line_no = 0;
  size_t cols = 0;
  size_t rows = 0;
  size_t first_data_line = 0;
  bool header = false;
  char *line;
  char *copy = malloc(size + 1);
  if (!copy) {
    free(text);
    set_error("nm_data_load_csv: out of memory");
    return NM_STATUS_ALLOC_FAILED;
  }
  memcpy(copy, text, size + 1);
  float *probe = NULL;
  while ((line = next_line(copy, size, &pos)) != NULL) {
    ++line_no;
    if (blank_or_comment(line))
      continue;
    if (cols == 0) {
      if (delimiter == 0)
        delimiter = detect_delimiter(line);
      cols = count_fields(line, delimiter);
      probe = malloc(cols * sizeof(float));
      if (!probe)
        break;
      size_t bad = 0;
      first_data_line = line_no;
      if (!parse_row(line, delimiter, cols, probe, &bad)) {
        header = is_header(line, delimiter);
        if (header)
          continue;
        set_error("nm_data_load_csv: %s line %zu column %zu is not a number",
                  path, line_no, bad);
        free(probe);
        free(copy);
        free(text);
        return NM_STATUS_FORMAT_ERROR;
      }
    } else if (count_fields(line, delimiter) != cols) {
      set_error("nm_data_load_csv: %s line %zu has %zu values, expected %zu",
                path, line_no, count_fields(line, delimiter), cols);
      free(probe);
      free(copy);
      free(text);
      return NM_STATUS_FORMAT_ERROR;
    }
    ++rows;
  }
  free(probe);
  free(copy);
  if (cols == 0 || rows == 0) {
    free(text);
    set_error("nm_data_load_csv: %s has no rows of numbers", path);
    return NM_STATUS_FORMAT_ERROR;
  }

  float *data = malloc(rows * cols * sizeof(float));
  if (!data) {
    free(text);
    set_error("nm_data_load_csv: out of memory");
    return NM_STATUS_ALLOC_FAILED;
  }
  /* Second pass: the numbers. */
  pos = 0;
  line_no = 0;
  size_t row = 0;
  while ((line = next_line(text, size, &pos)) != NULL) {
    ++line_no;
    if (blank_or_comment(line) || (header && line_no == first_data_line))
      continue;
    size_t bad = 0;
    if (!parse_row(line, delimiter, cols, data + row * cols, &bad)) {
      set_error("nm_data_load_csv: %s line %zu column %zu is not a number",
                path, line_no, bad);
      free(data);
      free(text);
      return NM_STATUS_FORMAT_ERROR;
    }
    ++row;
  }
  free(text);
  *out = nm_tensor_2d(data, rows, cols);
  return NM_STATUS_OK;
}

/* ---- Tables ------------------------------------------------------------- */

/* Rows and values per row of a tensor with data. */
static bool table_shape(const NmTensor *t, const char *fn, const char *what,
                        size_t *rows, size_t *cols) {
  size_t n = t ? nm_tensor_numel(t) : 0;
  if (!t || !t->data || n == 0 || t->ndim < 1) {
    set_error("%s: %s needs data and 1 to 4 non-zero dimensions", fn, what);
    return false;
  }
  *rows = t->dims[0];
  *cols = n / *rows;
  return true;
}

NmStatus nm_data_columns(const NmTensor *table, size_t first, size_t count,
                         NmTensor *out) {
  const char *fn = "nm_data_columns";
  size_t rows, cols;
  if (!out) {
    set_error("%s: out must not be NULL", fn);
    return NM_STATUS_INVALID_ARGUMENT;
  }
  *out = (NmTensor){0};
  if (!table_shape(table, fn, "table", &rows, &cols))
    return NM_STATUS_INVALID_ARGUMENT;
  if (count == 0 || first >= cols || count > cols - first) {
    set_error("%s: columns %zu..%zu outside the table's %zu columns", fn,
              first, first + count, cols);
    return NM_STATUS_INVALID_ARGUMENT;
  }
  float *data = malloc(rows * count * sizeof(float));
  if (!data) {
    set_error("%s: out of memory", fn);
    return NM_STATUS_ALLOC_FAILED;
  }
  for (size_t r = 0; r < rows; ++r)
    memcpy(data + r * count, table->data + r * cols + first,
           count * sizeof(float));
  *out = nm_tensor_2d(data, rows, count);
  return NM_STATUS_OK;
}

NmStatus nm_data_one_hot(const NmTensor *labels, size_t classes,
                         NmTensor *out) {
  const char *fn = "nm_data_one_hot";
  size_t rows, cols;
  if (!out) {
    set_error("%s: out must not be NULL", fn);
    return NM_STATUS_INVALID_ARGUMENT;
  }
  *out = (NmTensor){0};
  if (!table_shape(labels, fn, "labels", &rows, &cols))
    return NM_STATUS_INVALID_ARGUMENT;
  if (cols != 1) {
    set_error("%s: labels need one value per row, not %zu", fn, cols);
    return NM_STATUS_INVALID_ARGUMENT;
  }
  size_t largest = 0;
  for (size_t r = 0; r < rows; ++r) {
    float v = labels->data[r];
    if (!(v >= 0.0f) || v != floorf(v) || v > 16777216.0f) {
      set_error("%s: label %g in row %zu is not a class index (0, 1, 2, ...)",
                fn, (double)v, r);
      return NM_STATUS_INVALID_ARGUMENT;
    }
    if ((size_t)v > largest)
      largest = (size_t)v;
  }
  if (classes == 0)
    classes = largest + 1;
  else if (largest >= classes) {
    set_error("%s: label %zu does not fit %zu classes", fn, largest, classes);
    return NM_STATUS_INVALID_ARGUMENT;
  }
  float *data = calloc(rows * classes, sizeof(float));
  if (!data) {
    set_error("%s: out of memory", fn);
    return NM_STATUS_ALLOC_FAILED;
  }
  for (size_t r = 0; r < rows; ++r)
    data[r * classes + (size_t)labels->data[r]] = 1.0f;
  *out = nm_tensor_2d(data, rows, classes);
  return NM_STATUS_OK;
}

NmStatus nm_data_standardize(NmTensor *data, float *mean, float *std) {
  const char *fn = "nm_data_standardize";
  size_t rows, cols;
  if (!table_shape(data, fn, "data", &rows, &cols))
    return NM_STATUS_INVALID_ARGUMENT;
  float *m = mean ? mean : malloc(cols * sizeof(float));
  float *s = std ? std : malloc(cols * sizeof(float));
  if (!m || !s) {
    if (!mean)
      free(m);
    if (!std)
      free(s);
    set_error("%s: out of memory", fn);
    return NM_STATUS_ALLOC_FAILED;
  }
  for (size_t c = 0; c < cols; ++c) {
    double sum = 0.0;
    for (size_t r = 0; r < rows; ++r)
      sum += data->data[r * cols + c];
    double mu = sum / (double)rows;
    double sq = 0.0;
    for (size_t r = 0; r < rows; ++r) {
      double d = data->data[r * cols + c] - mu;
      sq += d * d;
    }
    double sigma = sqrt(sq / (double)rows);
    m[c] = (float)mu;
    s[c] = sigma > 1e-12 ? (float)sigma : 1.0f; /* constant column */
  }
  NmStatus status = nm_data_standardize_with(data, m, s);
  if (!mean)
    free(m);
  if (!std)
    free(s);
  return status;
}

NmStatus nm_data_standardize_with(NmTensor *data, const float *mean,
                                  const float *std) {
  const char *fn = "nm_data_standardize_with";
  size_t rows, cols;
  if (!mean || !std) {
    set_error("%s: mean and std must not be NULL", fn);
    return NM_STATUS_INVALID_ARGUMENT;
  }
  if (!table_shape(data, fn, "data", &rows, &cols))
    return NM_STATUS_INVALID_ARGUMENT;
  for (size_t c = 0; c < cols; ++c) {
    if (!(std[c] > 0.0f) || !isfinite(mean[c])) {
      set_error("%s: column %zu needs a finite mean and a positive std", fn, c);
      return NM_STATUS_INVALID_ARGUMENT;
    }
  }
  for (size_t r = 0; r < rows; ++r)
    for (size_t c = 0; c < cols; ++c)
      data->data[r * cols + c] = (data->data[r * cols + c] - mean[c]) / std[c];
  return NM_STATUS_OK;
}

/* ---- Shuffling ---------------------------------------------------------- */

static uint64_t splitmix64(uint64_t *state) {
  uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

static void swap_rows(float *data, size_t cols, size_t a, size_t b,
                      float *tmp) {
  memcpy(tmp, data + a * cols, cols * sizeof(float));
  memcpy(data + a * cols, data + b * cols, cols * sizeof(float));
  memcpy(data + b * cols, tmp, cols * sizeof(float));
}

NmStatus nm_data_shuffle(NmTensor *x, NmTensor *y, uint64_t seed) {
  const char *fn = "nm_data_shuffle";
  size_t rows, xcols, ycols = 0, yrows = 0;
  if (!table_shape(x, fn, "x", &rows, &xcols))
    return NM_STATUS_INVALID_ARGUMENT;
  if (y) {
    if (!table_shape(y, fn, "y", &yrows, &ycols))
      return NM_STATUS_INVALID_ARGUMENT;
    if (yrows != rows) {
      set_error("%s: x has %zu rows but y %zu", fn, rows, yrows);
      return NM_STATUS_INVALID_ARGUMENT;
    }
  }
  size_t widest = xcols > ycols ? xcols : ycols;
  float *tmp = malloc(widest * sizeof(float));
  if (!tmp) {
    set_error("%s: out of memory", fn);
    return NM_STATUS_ALLOC_FAILED;
  }
  uint64_t state = seed;
  for (size_t i = rows - 1; i > 0; --i) {
    size_t j = (size_t)(splitmix64(&state) % (i + 1));
    if (j == i)
      continue;
    swap_rows(x->data, xcols, i, j, tmp);
    if (y)
      swap_rows(y->data, ycols, i, j, tmp);
  }
  free(tmp);
  return NM_STATUS_OK;
}
