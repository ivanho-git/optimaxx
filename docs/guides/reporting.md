# Reporting Guide

Generate reports in multiple formats.

## Formats

- JSON
- HTML
- Markdown
- Console

## Example

```python
from optimax.report import generate_report

report = generate_report(
    hardware=hw,
    profile=profile,
    recommendations=recs,
)

print(report.to_console())
report.to_html()
report.to_markdown()
```

## Saving

```python
with open("report.html", "w") as f:
    f.write(report.to_html())
```
