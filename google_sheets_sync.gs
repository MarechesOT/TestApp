/**
 * Google Apps Script Web App — Free Online Database for Ma'areches Kovetz Ha'aros
 *
 * Columns (Row 1 headers created automatically on first run):
 *   id | name | title | body | haaros_json | tags | updated_at
 *
 * Setup (takes ~2 minutes):
 * 1. Create a new blank Google Sheet in your Google Drive.
 * 2. Open Extensions -> Apps Script, delete any starter code, and paste this file.
 * 3. Click Deploy -> New deployment -> Web app:
 *      - Execute as: Me
 *      - Who has access: Anyone (or Anyone with Google account)
 *    Copy the Web app URL (ends with /exec) and paste it into
 *    Ma'areches Kovetz Ha'aros -> Settings -> Online Database URL.
 */

var SHEET_NAME = "HaarosDB";
var HEADERS = ["id", "name", "title", "body", "haaros_json", "tags", "updated_at"];

function _getSheet() {
  var ss = SpreadsheetApp.getActiveSpreadsheet();
  var sheet = ss.getSheetByName(SHEET_NAME);
  if (!sheet) {
    sheet = ss.insertSheet(SHEET_NAME);
    sheet.appendRow(HEADERS);
    sheet.setFrozenRows(1);
  } else if (sheet.getLastRow() === 0) {
    sheet.appendRow(HEADERS);
    sheet.setFrozenRows(1);
  }
  return sheet;
}

function _jsonResponse(obj) {
  return ContentService
    .createTextOutput(JSON.stringify(obj))
    .setMimeType(ContentService.MimeType.JSON);
}

function doGet(e) {
  try {
    var action = (e && e.parameter && e.parameter.action) ? String(e.parameter.action) : "list";
    if (action !== "list") {
      return _jsonResponse({ ok: false, error: "Unsupported GET action: " + action });
    }
    var sheet = _getSheet();
    var lastRow = sheet.getLastRow();
    if (lastRow < 2) {
      return _jsonResponse({ ok: true, records: [] });
    }
    var values = sheet.getRange(2, 1, lastRow - 1, HEADERS.length).getValues();
    var records = [];
    for (var i = 0; i < values.length; i++) {
      var row = values[i];
      if (!row[0]) continue;
      records.push({
        id: String(row[0]),
        name: String(row[1] || ""),
        title: String(row[2] || ""),
        body: String(row[3] || ""),
        haaros_json: String(row[4] || "[]"),
        tags: String(row[5] || ""),
        updated_at: String(row[6] || "")
      });
    }
    return _jsonResponse({ ok: true, records: records });
  } catch (err) {
    return _jsonResponse({ ok: false, error: String(err) });
  }
}

function doPost(e) {
  var lock = LockService.getScriptLock();
  lock.waitLock(15000);
  try {
    var payload = JSON.parse(e.postData.contents || "{}");
    var action = String(payload.action || "upsert");
    var sheet = _getSheet();
    var lastRow = sheet.getLastRow();

    if (action === "delete") {
      var targetId = String(payload.id || "");
      if (!targetId || lastRow < 2) {
        return _jsonResponse({ ok: true, deleted: false });
      }
      var ids = sheet.getRange(2, 1, lastRow - 1, 1).getValues();
      for (var i = ids.length - 1; i >= 0; i--) {
        if (String(ids[i][0]) === targetId) {
          sheet.deleteRow(i + 2);
          return _jsonResponse({ ok: true, deleted: true, id: targetId });
        }
      }
      return _jsonResponse({ ok: true, deleted: false, id: targetId });
    }

    // Default: upsert
    var rec = payload.record || {};
    var rid = String(rec.id || Utilities.getUuid());
    var rowData = [
      rid,
      String(rec.name || ""),
      String(rec.title || ""),
      String(rec.body || ""),
      typeof rec.haaros_json === "string" ? rec.haaros_json : JSON.stringify(rec.haaros_json || []),
      String(rec.tags || ""),
      String(rec.updated_at || new Date().toISOString())
    ];

    if (lastRow >= 2) {
      var existingIds = sheet.getRange(2, 1, lastRow - 1, 1).getValues();
      for (var r = 0; r < existingIds.length; r++) {
        if (String(existingIds[r][0]) === rid) {
          sheet.getRange(r + 2, 1, 1, HEADERS.length).setValues([rowData]);
          return _jsonResponse({ ok: true, updated: true, id: rid });
        }
      }
    }

    sheet.appendRow(rowData);
    return _jsonResponse({ ok: true, created: true, id: rid });
  } catch (err) {
    return _jsonResponse({ ok: false, error: String(err) });
  } finally {
    lock.releaseLock();
  }
}
