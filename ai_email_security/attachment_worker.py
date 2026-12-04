import io
import json
import os
import sys
import zipfile
from pathlib import PurePosixPath

from .config import SETTINGS

WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
CONTENT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
DOCX_CONTENT_TYPE = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
)


class ExtractionLimit(ValueError):
    pass


class UnsupportedDocument(ValueError):
    pass


def result(status, reason=None, text="", truncated=False):
    return {"status": status, "reason": reason, "text": text, "truncated": truncated}


def memory_limit(maximum):
    if os.name == "nt":
        import win32api
        import win32job

        job = win32job.CreateJobObject(None, "")
        info = win32job.QueryInformationJobObject(
            job, win32job.JobObjectExtendedLimitInformation
        )
        limits = info["BasicLimitInformation"]
        limits["LimitFlags"] = (
            win32job.JOB_OBJECT_LIMIT_PROCESS_MEMORY
            | win32job.JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        )
        limits["ActiveProcessLimit"] = 1
        info["ProcessMemoryLimit"] = maximum
        win32job.SetInformationJobObject(
            job, win32job.JobObjectExtendedLimitInformation, info
        )
        win32job.AssignProcessToJobObject(job, win32api.GetCurrentProcess())
        return job
    import resource

    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    cap = min(maximum, hard) if hard != resource.RLIM_INFINITY else maximum
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    return None


def bounded_text(chunks, maximum, partial=False):
    fragments, used = [], 0
    for chunk in chunks:
        chunk = "".join(
            character
            for character in chunk
            if character.isprintable() or character in "\r\n\t"
        )
        remaining = maximum - used
        if len(chunk) > remaining:
            partial = True
        if remaining > 0:
            piece = chunk[:remaining]
            fragments.append(piece)
            used += len(piece)
    text = "".join(fragments)
    if partial:
        return result("partial", "content_limit", text, True)
    if not text.strip():
        return result("empty", "no_extractable_text")
    return result("extracted", text=text)


def plain_text(payload, maximum):
    from .attachment_analysis import text_encoding

    try:
        text = payload.decode(text_encoding(payload), errors="strict")
    except UnicodeError:
        return result("unsupported", "unsupported_encoding")
    if any(
        not character.isprintable() and character not in "\r\n\t" for character in text
    ):
        return result("unsupported", "non_text_content")
    return bounded_text([text], maximum)


def pdf_text(payload, maximum):
    from pypdf import PdfReader, apply_configuration

    options = SETTINGS["attachments"]
    size, objects, depth = (
        options[key]
        for key in ("pdf_stream_bytes", "pdf_object_limit", "pdf_tree_depth")
    )
    with apply_configuration(
        maximum_declared_stream_length=size,
        array_based_stream_maximum_output_length=size,
        array_maximum_element_count=objects,
        dictionary_maximum_element_count=objects,
        jbig2_maximum_output_length=size,
        lzw_maximum_output_length=size,
        run_length_maximum_output_length=size,
        zlib_maximum_output_length=size,
        brotli_maximum_output_length=size,
        zlib_maximum_recovery_input_length=size,
        image_maximum_buffer_size=size,
        stream_filters_maximum_length=4,
        stream_decoding_work_maximum_length=size * 4,
        stream_parsing_work_maximum_count=objects * 10,
        page_tree_maximum_entries=objects,
        page_tree_maximum_page_entries=objects,
        page_tree_maximum_depth=depth,
        xform_maximum_invocations_per_extraction=100,
        jbig2dec_binary=None,
    ):
        reader = PdfReader(
            io.BytesIO(payload),
            strict=True,
            root_object_recovery_limit=objects,
            xref_stream_maximum_entries=objects,
            xref_rebuild_maximum_entries=objects,
        )
        if reader.is_encrypted:
            return result("unsupported", "encrypted_document")
        pages = len(reader.pages)
        count = min(pages, options["pdf_max_pages"])
        chunks = (
            (reader.pages[index].extract_text() or "") + "\n" for index in range(count)
        )
        return bounded_text(chunks, maximum, partial=pages > count)


def validate_docx(archive):
    options = SETTINGS["attachments"]
    members = archive.infolist()
    if (
        len(members) > options["zip_max_entries"]
        or sum(item.file_size for item in members) > options["zip_uncompressed_bytes"]
    ):
        raise ExtractionLimit("archive_limit")
    seen, folded = set(), set()
    for item in members:
        name = item.filename.replace("\\", "/")
        lower = name.casefold()
        if (
            lower in folded
            or PurePosixPath(name).is_absolute()
            or ".." in PurePosixPath(name).parts
            or ":" in name
        ):
            raise UnsupportedDocument("invalid_container_paths")
        seen.add(name)
        folded.add(lower)
        if item.flag_bits & 1:
            raise UnsupportedDocument("encrypted_document")
        if item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise UnsupportedDocument("unsupported_compression")
        if item.file_size > max(1, item.compress_size) * options["zip_max_ratio"]:
            raise ExtractionLimit("archive_ratio_limit")
        if "vbaproject" in lower or lower.startswith("word/embeddings/"):
            raise UnsupportedDocument("active_or_embedded_document")
    if not {"[Content_Types].xml", "word/document.xml"} <= seen:
        raise UnsupportedDocument("not_supported_docx")


def bounded_zip_read(archive, name):
    maximum = SETTINGS["attachments"]["xml_bytes"]
    if archive.getinfo(name).file_size > maximum:
        raise ExtractionLimit("xml_limit")
    with archive.open(name) as stream:
        data = stream.read(maximum + 1)
    if len(data) > maximum:
        raise ExtractionLimit("xml_limit")
    return data


def bounded_xml_events(xml):
    from defusedxml.ElementTree import iterparse

    depth = 0
    for event, element in iterparse(
        io.BytesIO(xml),
        events=("start", "end"),
        forbid_dtd=True,
        forbid_entities=True,
        forbid_external=True,
    ):
        if event == "start":
            depth += 1
            if depth > SETTINGS["attachments"]["xml_depth"]:
                raise ExtractionLimit("xml_depth_limit")
        yield event, element, depth
        if event == "end":
            depth -= 1
            element.clear()


def word_chunks(xml):
    for event, element, depth in bounded_xml_events(xml):
        if event == "start" and depth == 1 and element.tag != f"{{{WORD_NS}}}document":
            raise UnsupportedDocument("not_supported_docx")
        if event == "end":
            if element.tag == f"{{{WORD_NS}}}t" and element.text:
                yield element.text
            elif element.tag in (f"{{{WORD_NS}}}p", f"{{{WORD_NS}}}br"):
                yield "\n"


def supported_content_types(xml):
    supported = False
    for event, element, depth in bounded_xml_events(xml):
        if event == "start" and depth == 1 and element.tag != f"{{{CONTENT_NS}}}Types":
            raise UnsupportedDocument("not_supported_docx")
        if (
            event == "start"
            and depth == 2
            and element.tag == f"{{{CONTENT_NS}}}Override"
            and element.get("PartName") == "/word/document.xml"
            and element.get("ContentType") == DOCX_CONTENT_TYPE
        ):
            supported = True
    return supported


def docx_text(payload, maximum):
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        validate_docx(archive)
        if not supported_content_types(
            bounded_zip_read(archive, "[Content_Types].xml")
        ):
            raise UnsupportedDocument("not_supported_docx")
        return bounded_text(
            word_chunks(bounded_zip_read(archive, "word/document.xml")), maximum
        )


def run(kind, maximum):
    options = SETTINGS["attachments"]
    try:
        guard = memory_limit(options["worker_memory_bytes"])
    except Exception:
        return result("limited", "worker_limit_unavailable")
    try:
        if type(maximum) is not int or not 1 <= maximum <= options["extract_chars"]:
            return result("limited", "content_limit")
        data = sys.stdin.buffer.read(options["extract_file_bytes"] + 1)
        if len(data) > options["extract_file_bytes"]:
            return result("limited", "file_limit")
        reader = {"text": plain_text, "pdf": pdf_text, "docx": docx_text}.get(kind)
        return (
            reader(data, maximum)
            if reader
            else result("unsupported", "unsupported_format")
        )
    except ExtractionLimit as exc:
        return result("limited", str(exc))
    except UnsupportedDocument as exc:
        return result("unsupported", str(exc))
    except MemoryError:
        return result("limited", "memory_limit")
    except Exception:
        return result("error", "parse_error")
    finally:
        if guard is not None:
            guard.Close()


if __name__ == "__main__":
    print(
        json.dumps(
            run(sys.argv[1], int(sys.argv[2])), ensure_ascii=True, allow_nan=False
        )
    )
