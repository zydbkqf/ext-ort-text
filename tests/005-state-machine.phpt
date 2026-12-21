--TEST--
Object state machine: not loaded -> loaded -> already loaded -> unloaded, single-flight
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

$session = new Session(__DIR__ . '/fixtures/text_contract.onnx');

$e = new Encoder();
echo 'fresh=', var_export($e->isLoaded(), true), "\n";

try { $e->encodeIds(["ids" => [[1]]]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'run before load: ', explode(':', $t->getMessage())[0], "\n"; }

$e->load([
    "model" => "/tmp/x.onnx",
    "session" => $session,
    "inputs" => ["inputIds" => "input_ids"],
    "outputs" => ["pooledEmbedding" => "pooler_output"],
    "pooling" => "none",
]);
echo 'loaded=', var_export($e->isLoaded(), true), "\n";

try { $e->load(["model" => "/tmp/y.onnx"]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'reload: ', explode(':', $t->getMessage())[0], "\n"; }

$e->unload();
echo 'after unload=', var_export($e->isLoaded(), true), "\n";
$e->unload();
echo 'double unload ok=', var_export($e->isLoaded(), true), "\n";
?>
--EXPECT--
fresh=false
run before load: NOT_LOADED
loaded=true
reload: ALREADY_LOADED
after unload=false
double unload ok=false
