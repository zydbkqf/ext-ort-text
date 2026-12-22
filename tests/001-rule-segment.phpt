--TEST--
SentenceSegmenter: splits text into UTF-16 spans, whitespace excluded (incl. Unicode spaces)
--SKIPIF--
<?php if (!extension_loaded('ort_text')) die('skip ort_text not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Text\SentenceSegmenter;

$seg = new SentenceSegmenter();
$seg->load([]);
$spans = $seg->segment([
    "Hello world. This is a test. Good bye!",
    "\u{00A0}Hello world.\u{3000}Second\u{2000}sentence!",
]);
foreach ($spans[0] as $span) {
    echo $span['start'], '-', $span['end'], "\n";
}
echo "---\n";
foreach ($spans[1] as $span) {
    echo $span['start'], '-', $span['end'], "\n";
}
?>
--EXPECT--
0-12
13-28
29-38
---
1-13
14-30
