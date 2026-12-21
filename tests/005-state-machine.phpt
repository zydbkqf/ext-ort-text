--TEST--
Object state machine: not loaded -> loaded -> already loaded -> unloaded, single-flight
--SKIPIF--
<?php if (!extension_loaded('ort_text')) die('skip ort_text not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Text\Encoder;

$e = new Encoder();
echo 'fresh=', var_export($e->isLoaded(), true), "\n";

try { $e->encodeIds(["ids" => [[1]]]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'run before load: ', explode(':', $t->getMessage())[0], "\n"; }

$e->load([
    "model" => "/tmp/x.onnx",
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
