def report_status(report, error=None):
    if report is None or error is not None:
        return "incomplete"
    if report.get("schema_version") == "comparison-v1":
        successful = sum(
            item["status"] == "success" for item in report["results"].values()
        )
        if not successful:
            return "incomplete"
        if successful < len(report["results"]):
            return "limited"
    return report.get("status", "completed")


def report_verdict(report):
    if not report:
        return None
    if report.get("final"):
        return report["final"].get("verdict")
    return (report.get("analysis") or {}).get("verdict")
