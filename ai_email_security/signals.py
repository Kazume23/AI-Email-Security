def signal(identifier, category, description, source, limitations=None):
    return {
        "id": identifier,
        "category": category,
        "description": description,
        "source": source,
        "limitations": limitations,
    }


def signal_descriptions(technical):
    return [item["description"] for item in technical["signals"]]
