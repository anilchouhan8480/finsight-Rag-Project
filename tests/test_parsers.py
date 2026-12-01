from finsight.ingest import parse_file
from finsight.ingest.html_parser import parse_html


def test_pdf_borderless_table_rows_are_rebuilt(filing_pdfs):
    path, filing = filing_pdfs[0]
    doc = parse_file(path)
    tables = [b.text for p in doc.pages for b in p.blocks if b.kind == "table"]
    statement = next(t for t in tables if "Net sales" in t)
    # "$" and the amount are separate words far apart on the page, but end up in one cell.
    assert f"Net sales | ${filing.revenue:,} | $9,999" in statement
    assert "Net income | 2,001 | (123)" in statement


def test_pdf_running_headers_and_page_numbers_are_removed(filing_pdfs):
    doc = parse_file(filing_pdfs[0][0])
    all_lines = [line for page in doc.pages for line in page.text.split("\n")]
    assert not any("Form 10-K" in line and "|" in line for line in all_lines)
    assert not any(line.strip().isdigit() for line in all_lines)
    assert doc.num_pages == 6


def test_html_pages_hidden_xbrl_and_financial_tables():
    html = """<html><body>
      <div style="display:none"><ix:header>dei:SecretContext 123</ix:header></div>
      <p>Item 7. Management's Discussion and Analysis</p>
      <p>Revenue grew strongly.<br/>Margins expanded.</p>
      <hr style="page-break-after: always"/>
      <table>
        <tr><td></td><td>2023</td><td></td><td>2022</td></tr>
        <tr><td>Net loss</td><td>$</td><td>(1,234</td><td>)</td>
            <td>$</td><td>(987</td><td>)</td></tr>
      </table>
      <div style="page-break-before:always"><p>Page three text.</p></div>
    </body></html>"""
    doc = parse_html(html)
    assert [p.number for p in doc.pages] == [1, 2, 3]
    full_text = "\n".join(p.text for p in doc.pages)
    assert "SecretContext" not in full_text
    assert doc.pages[0].blocks[1].text == "Revenue grew strongly.\nMargins expanded."
    table = doc.pages[1].blocks[0]
    assert table.kind == "table"
    assert table.text.splitlines() == ["2023 | 2022", "Net loss | $(1,234) | $(987)"]


def test_html_layout_tables_become_text():
    html = (
        "<html><body><table><tr><td>•</td><td>We depend on key suppliers.</td></tr>"
        "</table></body></html>"
    )
    doc = parse_html(html)
    assert [b.kind for b in doc.pages[0].blocks] == ["text"]
