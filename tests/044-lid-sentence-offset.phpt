--TEST--
LanguageDetector.detectSentences: out-of-range segment offsets are rejected before the loaded-model check
--SKIPIF--
<?php if (!extension_loaded('ort_text')) die('skip ort_text not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Text\LanguageDetector;

function code(\Throwable $x): string { return explode(':', $x->getMessage())[0]; }

$lid = new LanguageDetector();

// 4294967297 = 2^32+1 wraps to a small int32 after narrowing; the range check
// must run on the original 64-bit value and reject it as INVALID_INPUT.
$overflow = false;
try {
    $lid->detectSentences('a', [['start' => 0, 'end' => 4294967297]]);
} catch (\OnnxRuntime\Text\TextException $x) {
    $overflow = code($x) === 'INVALID_INPUT';
}

// A well-formed segment reaches the model-loaded check, which fires first here.
$notLoaded = false;
try {
    $lid->detectSentences('a', [['start' => 0, 'end' => 1]]);
} catch (\OnnxRuntime\Text\TextException $x) {
    $notLoaded = code($x) === 'NOT_LOADED';
}

$malformed = false;
try {
    $lid->detectSentences('a', [['start' => 0]]);
} catch (\OnnxRuntime\Text\TextException $x) {
    $malformed = code($x) === 'INVALID_INPUT';
}

echo 'overflow=', $overflow ? 'yes' : 'no', "\n";
echo 'notLoaded=', $notLoaded ? 'yes' : 'no', "\n";
echo 'malformed=', $malformed ? 'yes' : 'no', "\n";
?>
--EXPECT--
overflow=yes
notLoaded=yes
malformed=yes
