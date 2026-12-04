# Workbook compatibility fixture

`legacy_readings.xls` is a genuine Excel BIFF8/OLE workbook generated with `xlwt==1.3.0`, not a renamed `.xlsx`. The synthetic sheets are `North` (`N-01`, `7.25`, `2025-01-02`) and `South` (`S-02`, `12.5`, `2025-02-03`), with headers `Asset`, `Reading`, `Observed on`. The last column uses an Excel date cell. Tests generate the OOXML counterpart with openpyxl; xlwt is not a runtime or test dependency.
