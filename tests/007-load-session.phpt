--TEST--
load() requires a valid core Session; missing or unresolvable Session fails the load
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/text_contract.onnx')) die('skip contract fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Text\Encoder;

function load(array $config): string {
    try { (new Encoder())->load($config); return 'NO-THROW'; }
    catch (\OnnxRuntime\Text\TextException $t) { return explode(':', $t->getMessage())[0]; }
}

$base = [
    "model" => "/tmp/x.onnx",
    "inputs" => ["inputIds" => "input_ids"],
    "outputs" => ["pooledEmbedding" => "pooler_output"],
    "pooling" => "none",
];

echo 'missing session: ', load($base), "\n";
echo 'non-session object: ', load($base + ["session" => new stdClass()]), "\n";

$session = new Session(__DIR__ . '/fixtures/text_contract.onnx');
$mismatch = $base;
$mismatch["session"] = $session;
$mismatch["inputs"] = ["inputIds" => "bogus"];
echo 'input name mismatch: ', load($mismatch), "\n";

$ok = new Encoder();
$ok->load($base + ["session" => $session]);
echo 'loaded=', var_export($ok->isLoaded(), true), "\n";
?>
--EXPECT--
missing session: CONFIG_INVALID
non-session object: MODEL_LOAD_FAILED
input name mismatch: MODEL_CONTRACT_MISMATCH
loaded=true
