--TEST--
SentenceSegmenter: splits text into UTF-16 spans, whitespace excluded (incl. Unicode spaces)
--SKIPIF--
<?php if (!extension_loaded('ort_text')) die('skip ort_text not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Text\SentenceSegmenter;

$seg = new SentenceSegmenter();
$seg->load([]);
echo "builtin: ", json_encode($seg->availableBuiltinLanguages()), "\n";
$spans = $seg->segment([
    "Hello world. This is a test. Good bye!",
    "\u{00A0}Hello world.\u{3000}Second\u{2000}sentence!",
    "\u{0085}Hello world.\u{0085}Second",
    "etc. And more.",
]);
foreach ($spans as $s => $sentence) {
    if ($s > 0) echo "---\n";
    foreach ($sentence as $span) {
        echo $span['start'], '-', $span['end'], "\n";
    }
}
?>
--EXPECT--
builtin: ["en"]
0-12
13-28
29-38
---
1-13
14-30
---
1-13
14-20
---
0-4
5-14
