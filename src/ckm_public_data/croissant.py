"""Croissant 1.0 record (with Responsible AI fields) for a table that has a data dictionary.

build() writes the machine-readable description from the same data dictionary the readiness module scores, so the
metadata cannot drift from the table: one field per variable, with its definition, unit, codes and SCHARE Core CDE
mapping in the description. Properties that are not known yet (for example a publication date or a data license before
release) are left out, never filled with a placeholder; readiness.metadata() then reports them as missing.

Specification: docs.mlcommons.org/croissant/docs/croissant-spec.html (1.0) and the Croissant RAI 1.0 vocabulary.
Validate with the optional mlcroissant package: readiness.metadata(record).

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-6, 2026-12-21.
"""
import json
import re

from ckm_public_data.readiness import CROISSANT_CONFORMS, RAI_CONFORMS, RAI_FIELDS, load_dictionary

CONTEXT = {
    "@language": "en", "@vocab": "https://schema.org/", "citeAs": "cr:citeAs", "column": "cr:column",
    "conformsTo": "dct:conformsTo", "cr": "http://mlcommons.org/croissant/", "rai": "http://mlcommons.org/croissant/RAI/",
    "data": {"@id": "cr:data", "@type": "@json"}, "dataType": {"@id": "cr:dataType", "@type": "@vocab"},
    "dct": "http://purl.org/dc/terms/", "examples": {"@id": "cr:examples", "@type": "@json"}, "extract": "cr:extract",
    "field": "cr:field", "fileProperty": "cr:fileProperty", "fileObject": "cr:fileObject", "fileSet": "cr:fileSet",
    "format": "cr:format", "includes": "cr:includes", "isLiveDataset": "cr:isLiveDataset", "jsonPath": "cr:jsonPath",
    "key": "cr:key", "md5": "cr:md5", "parentField": "cr:parentField", "path": "cr:path",
    "recordSet": "cr:recordSet", "references": "cr:references", "regex": "cr:regex", "repeated": "cr:repeated",
    "replace": "cr:replace", "sc": "https://schema.org/", "separator": "cr:separator", "source": "cr:source",
    "subField": "cr:subField", "transform": "cr:transform",
}
_TYPES = {"numeric": "sc:Float", "boolean": "sc:Boolean", "categorical": "sc:Text", "id": "sc:Text"}


def _slug(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(s)).strip("-")


def field_description(row):
    """Definition, unit, allowed values, standard code and SCHARE Core CDE of one dictionary row, as text."""
    parts = [row.definition or row.label or row.variable]
    if row.unit:
        parts.append(f"Unit: {row.unit}")
    if row.allowed:
        parts.append(f"Values: {row.allowed.replace(';', '; ')}")
    if row.code:
        parts.append(f"Code: {row.code_system} {row.code}")
    if row.ccde:
        m = f" ({row.ccde_match}{': ' + row.ccde_note if row.ccde_note else ''})" if row.ccde_match else ""
        parts.append(f"SCHARE Core CDE: {row.ccde}{m}")
    if row.derived_from:
        parts.append(f"Derived from: {row.derived_from.replace(';', ', ')}")
    return ". ".join(p.rstrip(".") for p in parts) + "."


def build(name, description, dictionary, table_file, table_sha256, sources=(), rai=None, properties=None,
          record_set="records"):
    """Croissant 1.0 JSON-LD (a dict) for one CSV table.

    dictionary: data dictionary of the table; table_file, table_sha256: the CSV (a path relative to the record, or a
    URL) and its checksum; sources: [{"name", "url", "sha256"}] files the table was built from; rai: {RAI property:
    text} using the names in readiness.RAI_FIELDS; properties: other schema.org properties (url, creator, license,
    version, datePublished, citeAs). None or empty values are omitted, not filled in."""
    dd = load_dictionary(dictionary)
    unknown = sorted(set(rai or {}) - set(RAI_FIELDS))
    if unknown:
        raise ValueError(f"unknown RAI properties: {unknown}")
    table_id = _slug(table_file.rsplit("/", 1)[-1])
    files = [{"@type": "cr:FileObject", "@id": table_id, "name": table_id, "description": "The harmonized table",
              "contentUrl": table_file, "encodingFormat": "text/csv", "sha256": table_sha256}]
    for s in sources:
        files.append({"@type": "cr:FileObject", "@id": f"source-{_slug(s['name'])}", "name": f"source-{_slug(s['name'])}",
                      "description": "Source file the table was built from", "contentUrl": s["url"],
                      "encodingFormat": "application/octet-stream", "sha256": s["sha256"]})
    fields = [{"@type": "cr:Field", "@id": f"{record_set}/{r.variable}", "name": f"{record_set}/{r.variable}",
               "description": field_description(r), "dataType": _TYPES.get(r.type, "sc:Text"),
               "source": {"fileObject": {"@id": table_id}, "extract": {"column": r.variable}}}
              for r in dd.itertuples()]
    record = {"@context": CONTEXT, "@type": "sc:Dataset", "conformsTo": [CROISSANT_CONFORMS, RAI_CONFORMS],
              "name": name, "description": description}
    record.update({k: v for k, v in (properties or {}).items() if v})
    record.update({k: v for k, v in (rai or {}).items() if v})
    record["distribution"] = files
    record["recordSet"] = [{"@type": "cr:RecordSet", "@id": record_set, "name": record_set, "field": fields}]
    return record


def to_file(record, path):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
