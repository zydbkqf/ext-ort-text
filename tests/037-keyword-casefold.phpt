--TEST--
KeywordExtractor: Unicode case folding groups mixed-case Latin/Cyrillic/Greek terms and matches stopwords case-insensitively
--SKIPIF--
<?php if (!extension_loaded('ort_text')) die('skip ort_text not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Text\KeywordExtractor;

// Mixed-case terms fold to one key across Latin, Cyrillic and Greek scripts.
$ex = new KeywordExtractor();
$ex->load(["filterStopwords" => false]);
$out = $ex->extract("CAFÉ café ПРИВЕТ привет ΑΒΓ αβγ", ["topK" => 20]);
foreach ($out as $row) {
    echo $row['keyword'], " freq=", $row['frequency'], "\n";
}

// NFC compose then case fold: precomposed é (U+00E9) and decomposed
// e + combining acute (U+0301) group to the same key.
echo "---\n";
$nfc = new KeywordExtractor();
$nfc->load(["filterStopwords" => false]);
$nfcOut = $nfc->extract("é e\xCC\x81", ["topK" => 10]);
foreach ($nfcOut as $row) {
    echo $row['keyword'], " freq=", $row['frequency'], "\n";
}

// A caller stopword given in uppercase matches the lowercase text.
echo "---\n";
$sw = new KeywordExtractor();
$sw->load(["stopwords" => ["CAFÉ"]]);
$swOut = $sw->extract("café café", ["topK" => 10]);
echo "remaining=", count($swOut), "\n";
?>
--EXPECT--
CAFÉ freq=2
ПРИВЕТ freq=2
ΑΒΓ freq=2
---
é freq=2
---
remaining=0
