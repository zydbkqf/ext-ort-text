--TEST--
Lemmatizer: lookup key normalisation and original lemma spelling are preserved
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Text\Lemmatizer;

$body = "Studies\tstudy\nwent\tGo\n";
$dict = tempnam(sys_get_temp_dir(), 'ortt_lemma_uni');
file_put_contents($dict, $body);

$l = new Lemmatizer();
$l->load(['language' => 'en', 'dictionary' => $dict]);

foreach (['studies', 'went', 'xyzzy'] as $word) {
    $t = $l->lemmatize($word)[0];
    echo $t['text'], '|', $t['lemma'], '|', $t['source'], "\n";
}

$l->unload();
@unlink($dict);
?>
--EXPECT--
studies|study|dict
went|Go|dict
xyzzy|xyzzy|identity
