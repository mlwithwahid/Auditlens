"""Dependency-free lexical validation for verifier SQL; Docker remains the real boundary."""

from dataclasses import dataclass

VERIFIER_TABLE_NAME = "data"

FORBIDDEN_KEYWORDS = {
    "ALTER",
    "ATTACH",
    "CALL",
    "CHECKPOINT",
    "COMMIT",
    "COPY",
    "CREATE",
    "DEALLOCATE",
    "DELETE",
    "DETACH",
    "DROP",
    "EXPORT",
    "IMPORT",
    "INSERT",
    "INSTALL",
    "LOAD",
    "PREPARE",
    "PRAGMA",
    "RESET",
    "ROLLBACK",
    "SET",
    "TRUNCATE",
    "UPDATE",
    "USE",
    "VACUUM",
}
FORBIDDEN_EXTERNAL_FUNCTIONS = {
    "csv_scan",
    "file_open",
    "file_read",
    "file_write",
    "glob",
    "httpfs",
    "http_get",
    "http_head",
    "http_post",
    "http_put",
    "iceberg_scan",
    "json_scan",
    "parquet_scan",
    "read_blob",
    "read_file",
    "readfile",
    "sqlite_scan",
    "postgres_scan",
    "mysql_scan",
    "urlopen",
    "urlread",
    "writefile",
}


class SQLValidationError(ValueError):
    """Raised when SQL violates the verifier's restricted query contract."""


@dataclass(frozen=True)
class _Token:
    text: str
    kind: str
    depth: int


def _scan_sql(sql: str) -> list[_Token]:
    tokens: list[_Token] = []
    depth = 0
    index = 0
    semicolon_seen = False

    while index < len(sql):
        char = sql[index]
        if char.isspace():
            index += 1
            continue
        if char == "'":
            index += 1
            while index < len(sql):
                if sql[index] == "'":
                    if index + 1 < len(sql) and sql[index + 1] == "'":
                        index += 2
                        continue
                    index += 1
                    break
                index += 1
            else:
                raise SQLValidationError("Unterminated SQL string literal.")
            continue
        if char == '"':
            index += 1
            identifier = []
            while index < len(sql):
                if sql[index] == '"':
                    if index + 1 < len(sql) and sql[index + 1] == '"':
                        identifier.append('"')
                        index += 2
                        continue
                    index += 1
                    break
                identifier.append(sql[index])
                index += 1
            else:
                raise SQLValidationError("Unterminated quoted SQL identifier.")
            tokens.append(_Token("".join(identifier), "identifier", depth))
            continue
        if sql.startswith("--", index) or sql.startswith("/*", index):
            raise SQLValidationError("SQL comments are not allowed.")
        if char == ";":
            if semicolon_seen:
                raise SQLValidationError("Only one SQL statement is allowed.")
            semicolon_seen = True
            if sql[index + 1:].strip():
                raise SQLValidationError("Only one SQL statement is allowed.")
            index += 1
            continue
        if char == "(":
            tokens.append(_Token(char, "symbol", depth))
            depth += 1
            index += 1
            continue
        if char == ")":
            depth -= 1
            if depth < 0:
                raise SQLValidationError("Unbalanced SQL parentheses.")
            tokens.append(_Token(char, "symbol", depth))
            index += 1
            continue
        if char.isalpha() or char == "_":
            end = index + 1
            while end < len(sql) and (sql[end].isalnum() or sql[end] in "_$"):
                end += 1
            tokens.append(_Token(sql[index:end].upper(), "word", depth))
            index = end
            continue
        tokens.append(_Token(char, "symbol", depth))
        index += 1

    if depth:
        raise SQLValidationError("Unbalanced SQL parentheses.")
    if not tokens:
        raise SQLValidationError("SQL must contain one SELECT statement.")
    return tokens


def _is_forbidden_function(token: _Token) -> bool:
    name = token.text.casefold()
    return (
        name in FORBIDDEN_EXTERNAL_FUNCTIONS
        or name.startswith(("read_", "write_", "http_", "url_"))
        or name.endswith("_scan")
    )


def _skip_parenthesized(tokens: list[_Token], position: int) -> int:
    opening_depth = tokens[position].depth
    for index in range(position + 1, len(tokens)):
        token = tokens[index]
        if token.kind == "symbol" and token.text == ")" and token.depth == opening_depth:
            return index + 1
    return len(tokens)


def _cte_names(tokens: list[_Token]) -> set[str]:
    names = set()
    for position, token in enumerate(tokens):
        if token.kind != "word" or token.text != "WITH":
            continue

        depth = token.depth
        cursor = position + 1
        if (
            cursor < len(tokens)
            and tokens[cursor].depth == depth
            and tokens[cursor].kind == "word"
            and tokens[cursor].text == "RECURSIVE"
        ):
            cursor += 1

        while cursor < len(tokens):
            name = tokens[cursor]
            if name.depth != depth or name.kind not in {"word", "identifier"}:
                break
            names.add(name.text.casefold())
            cursor += 1

            if (
                cursor < len(tokens)
                and tokens[cursor].kind == "symbol"
                and tokens[cursor].text == "("
                and tokens[cursor].depth == depth
            ):
                cursor = _skip_parenthesized(tokens, cursor)

            if (
                cursor >= len(tokens)
                or tokens[cursor].depth != depth
                or tokens[cursor].kind != "word"
                or tokens[cursor].text != "AS"
            ):
                break
            cursor += 1

            if (
                cursor < len(tokens)
                and tokens[cursor].depth == depth
                and tokens[cursor].kind == "word"
                and tokens[cursor].text == "NOT"
            ):
                cursor += 1
            if (
                cursor < len(tokens)
                and tokens[cursor].depth == depth
                and tokens[cursor].kind == "word"
                and tokens[cursor].text == "MATERIALIZED"
            ):
                cursor += 1
            if (
                cursor >= len(tokens)
                or tokens[cursor].kind != "symbol"
                or tokens[cursor].text != "("
                or tokens[cursor].depth != depth
            ):
                break
            cursor = _skip_parenthesized(tokens, cursor)

            if (
                cursor < len(tokens)
                and tokens[cursor].kind == "symbol"
                and tokens[cursor].text == ","
                and tokens[cursor].depth == depth
            ):
                cursor += 1
                continue
            break
    return names


def _validate_relation(
    tokens: list[_Token],
    position: int,
    cte_names: set[str],
) -> None:
    if position >= len(tokens):
        return
    relation = tokens[position]
    if relation.kind == "symbol" and relation.text == "(":
        return
    if relation.kind not in {"word", "identifier"}:
        return

    name = relation.text.casefold()
    following = tokens[position + 1] if position + 1 < len(tokens) else None
    if following is not None and following.text == ".":
        raise SQLValidationError("Qualified table references are not allowed.")
    if name not in {VERIFIER_TABLE_NAME.casefold(), *cte_names}:
        raise SQLValidationError(
            f"Only table '{VERIFIER_TABLE_NAME}' may be referenced "
            f"(found '{relation.text}')."
        )


def _validate_table_references(tokens: list[_Token]) -> None:
    cte_names = _cte_names(tokens)
    clause_end_words = {
        "EXCEPT",
        "GROUP",
        "HAVING",
        "INTERSECT",
        "LIMIT",
        "ORDER",
        "QUALIFY",
        "RETURNING",
        "UNION",
        "WHERE",
        "WINDOW",
    }

    for position, token in enumerate(tokens):
        if token.kind != "word" or token.text not in {"FROM", "JOIN"}:
            continue
        _validate_relation(tokens, position + 1, cte_names)
        if token.text != "FROM":
            continue

        depth = token.depth
        for index in range(position + 1, len(tokens)):
            following = tokens[index]
            if following.depth < depth:
                break
            if (
                following.depth == depth
                and following.kind == "word"
                and following.text in clause_end_words
            ):
                break
            if (
                following.depth == depth
                and following.kind == "symbol"
                and following.text == ","
            ):
                _validate_relation(tokens, index + 1, cte_names)


def validate_sql(sql: str) -> str:
    """Accept one read-only SELECT and restrict lexical FROM/JOIN references to data.

    This is not a full SQL parser: dialect-specific relation syntax and CTE scoping can be
    misclassified, and passing validation does not establish query semantics or execution safety.
    Docker remains the real boundary for execution safety.
    """
    if not isinstance(sql, str) or not sql.strip():
        raise SQLValidationError("SQL must be a non-empty string.")

    tokens = _scan_sql(sql)
    words = [token for token in tokens if token.kind == "word"]
    if tokens[0].kind != "word" or tokens[0].text not in {"SELECT", "WITH"}:
        raise SQLValidationError("SQL must be a single SELECT or read-only WITH ... SELECT.")

    if words[0].text == "WITH" and not any(
        token.text == "SELECT" and token.depth == 0 for token in words[1:]
    ):
        raise SQLValidationError("A WITH query must end in a top-level SELECT.")

    _validate_table_references(tokens)

    for position, token in enumerate(tokens):
        if token.kind == "word" and token.text in FORBIDDEN_KEYWORDS:
            raise SQLValidationError(f"Forbidden SQL keyword: {token.text}.")
        if token.kind in {"word", "identifier"} and _is_forbidden_function(token):
            following = tokens[position + 1] if position + 1 < len(tokens) else None
            if following is not None and following.text == "(":
                raise SQLValidationError(f"Forbidden external-data function: {token.text}.")
        if token.kind == "word" and token.text == "HTTPFS":
            raise SQLValidationError("External extension name HTTPFS is not allowed.")

    return sql
