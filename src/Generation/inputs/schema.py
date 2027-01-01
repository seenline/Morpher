import json
import re
from pathlib import Path

from Generation.tools.models import Column, SchemaGraph, Table


def load_schema(path: Path) -> SchemaGraph:
    text = path.read_text(encoding="utf-8")
    tables: list[Table] = []
    columns: list[Column] = []
    blocks = re.finditer(r"(?is)CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([\w.]+)\s*\((.*?)\)\s*;", text)
    for match in blocks:
        table_name = match.group(1).split(".")[-1]
        if table_name == "_dataset_metadata":
            continue
        table_columns: list[Column] = []
        ordinal = 0
        for raw in match.group(2).splitlines():
            line = raw.strip().rstrip(",")
            col_match = re.match(r"^([\w]+)\s+([\w]+(?:\s*\([^)]*\))?(?:\s+WITH(?:OUT)?\s+TIME\s+ZONE)?)", line, re.I)
            if not col_match or line.upper().startswith(("PRIMARY ", "FOREIGN ", "UNIQUE ", "CHECK ", "CONSTRAINT ")):
                continue
            inline_fk = re.search(r"(?i)REFERENCES\s+([\w.]+)\s*\(([^)]+)\)", line)
            target = inline_fk.group(1).split(".")[-1] if inline_fk else None
            target_column = inline_fk.group(2).split(",")[0].strip().split(".")[-1] if inline_fk else None
            col = Column(table=table_name, name=col_match.group(1), data_type=col_match.group(2), ordinal=ordinal,
                         is_primary_key="PRIMARY KEY" in line.upper(),
                         foreign_key_to=f"{target}.{target_column}" if target and target_column else None)
            table_columns.append(col)
            if inline_fk:
                col.foreign_key_group = f"{table_name}:{col.name}"
            columns.append(col)
            ordinal += 1
        local_columns = {column.name.lower(): column for column in table_columns}
        for fk in re.finditer(r"(?is)FOREIGN\s+KEY\s*\(([^)]+)\)\s+REFERENCES\s+([\w.]+)\s*\(([^)]+)\)", match.group(2)):
            source = [item.strip().split(".")[-1].lower() for item in fk.group(1).split(",")]
            target_table = fk.group(2).split(".")[-1]
            target = [item.strip().split(".")[-1] for item in fk.group(3).split(",")]
            for source_name, target_name in zip(source, target):
                if source_name in local_columns:
                    local_columns[source_name].foreign_key_to = f"{target_table}.{target_name}"
                    local_columns[source_name].foreign_key_group = f"{table_name}:{','.join(source)}"
        for pk in re.finditer(r"(?is)PRIMARY\s+KEY\s*\(([^)]+)\)", match.group(2)):
            for name in (item.strip().split(".")[-1].lower() for item in pk.group(1).split(",")):
                if name in local_columns:
                    local_columns[name].is_primary_key = True
        tables.append(Table(name=table_name, columns=table_columns))
    schema_match = re.search(r"(?i)CREATE\s+SCHEMA\s+(?:IF\s+NOT\s+EXISTS\s+)?([\w]+)", text)
    marker = re.search(r'^-- MORPHER_LOGICAL_RELATIONS: (.+)$',text,re.M)
    if marker:
        metadata = {f'{c.table}.{c.name}':c for c in columns}
        for relation in json.loads(marker.group(1)):
            source, target = relation['from'].lower(), relation['to'].lower()
            if source not in metadata or target not in metadata:
                raise ValueError('unknown column in benchmark logical relationship')
            metadata[source].foreign_key_to = target
            metadata[source].foreign_key_group = 'logical:'+source
    schema_name = schema_match.group(1) if schema_match else None
    return SchemaGraph(schema_name=schema_name, tables=tables, columns=columns)
