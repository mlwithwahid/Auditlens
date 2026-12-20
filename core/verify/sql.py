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


def validate_sql(sql: str) -> str:
    """Accept one read-only SELECT; Docker remains the real boundary for execution safety."""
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
