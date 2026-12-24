--TEST--
Tokenizer: malformed/hostile tokenizer.json rejects as MODEL_LOAD_FAILED without crashing the PHP process
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Text\Tokenizer;

function code(\Throwable $x): string { return explode(':', $x->getMessage())[0]; }

// Each blob is written to a temp file and loaded through the real PHP entry.
// A rejected blob must surface as MODEL_LOAD_FAILED; a crash here would abort
// the run rather than reach the assertion.
$cases = [
    'invalid json' => '{not json',
    'top-level array' => '[1,2,3]',
    'model type wrong' => '{"model":{"type":"Nope"}}',
    'vocab array' => '{"model":{"type":"BPE","vocab":[1,2,3],"merges":[]}}',
    'merges object' => '{"model":{"type":"BPE","vocab":{"a":0},"merges":{"x":1}}}',
    'merge tuple overflow' => '{"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[["a","b"]]}}',
    'merge string overflow' => '{"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":["a b"]}}',
    'merge prefix underflow' => '{"model":{"type":"BPE","continuing_subword_prefix":"__","vocab":{"__a":0,"b":1},"merges":[["__a","b"]]}}',
];

foreach ($cases as $name => $json) {
    $file = tempnam(sys_get_temp_dir(), 'ort_tok_');
    file_put_contents($file, $json);
    $rejected = false;
    try {
        (new Tokenizer())->load(['tokenizer' => $file]);
    } catch (\OnnxRuntime\Text\TextException $x) {
        $rejected = code($x) === 'MODEL_LOAD_FAILED';
    }
    @unlink($file);
    echo $name, '=', $rejected ? 'rejected' : 'ACCEPTED', "\n";
}
?>
--EXPECT--
invalid json=rejected
top-level array=rejected
model type wrong=rejected
vocab array=rejected
merges object=rejected
merge tuple overflow=rejected
merge string overflow=rejected
merge prefix underflow=rejected
