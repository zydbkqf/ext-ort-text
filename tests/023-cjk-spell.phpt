--TEST--
CjkSpellChecker: lexicon/confusion/pinyin load, homophone/word suggestion and rejection paths
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!file_exists(__DIR__ . '/fixtures/cjk_lexicon.txt')) die('skip fixture missing');
if (!file_exists(__DIR__ . '/fixtures/cjk_confusion.txt')) die('skip fixture missing');
if (!file_exists(__DIR__ . '/fixtures/cjk_pinyin.txt')) die('skip fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Text\CjkSpellChecker;

function code(\Throwable $x): string { return explode(':', $x->getMessage())[0]; }

$lex = __DIR__ . '/fixtures/cjk_lexicon.txt';
$conf = __DIR__ . '/fixtures/cjk_confusion.txt';
$py = __DIR__ . '/fixtures/cjk_pinyin.txt';

try { (new CjkSpellChecker())->load([]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'no lexicon: ', code($x), "\n"; }

try { (new CjkSpellChecker())->load(['lexicon' => $lex]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'no source: ', code($x), "\n"; }

$c = new CjkSpellChecker();
$c->load(['lexicon' => $lex, 'confusion' => $conf, 'pinyin' => $py]);

try {
    (new CjkSpellChecker())->load(['lexicon' => $lex, 'confusion' => $conf, 'pinyin' => $py,
        'expectedDigest' => str_repeat('0', 64)]);
    echo 'cjk digest: accepted', "\n";
} catch (\OnnxRuntime\Text\TextException $x) { echo 'cjk digest: ', code($x), "\n"; }

$out = $c->check('按步就班');
echo 'suggestionCount=', count($out), "\n";
foreach ($out as $i => $s) {
    echo $i, ': start=', $s['start'], ' end=', $s['end'], ' original=', $s['original'],
         ' errorType=', $s['errorType'], "\n";
    foreach ($s['candidates'] as $hit) {
        echo 'candidate: ', $hit['text'], "\n";
    }
}

$blank = $c->check('   ');
echo 'blankCount=', count($blank), "\n";

try { $c->check("\xff\xfe"); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'bad utf8: ', code($x), "\n"; }
?>
--EXPECT--
no lexicon: CONFIG_INVALID
no source: CONFIG_INVALID
cjk digest: CONFIG_INVALID
suggestionCount=1
0: start=0 end=4 original=按步就班 errorType=homophone
candidate: 按部就班
blankCount=0
bad utf8: INVALID_UNICODE_INPUT
