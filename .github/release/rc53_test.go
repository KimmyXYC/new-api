package release

import (
	"crypto/sha256"
	"fmt"
	"os"
)

// The marketplace snapshot predates the host. Permit only the exact reviewed
// pairs below on the fork's rc.53 tag. Neither side can change independently.
// Host: QuantumNous/new-api@910718fc6bc3e70d3acfce74ddea47fd8d0556f6
// Market: QuantumNous/new-api-plugins@18cb3a37fe459f3b8d9bbc8744454d3a0227e8bd
func rc53Snapshot(name string, host, market []byte) bool {
	if os.Getenv("GITHUB_REPOSITORY") != "KimmyXYC/new-api" || os.Getenv("GITHUB_REF") != "refs/tags/v1.0.0-rc.53" {
		return false
	}
	pairs := map[string][2]string{
		"doubao@1.6.0/1.5.1": {
			"73c3c8c1b9bba9d45ef88d5184602f9c602e6becfa988b02d38bd44c91577306",
			"8db924578e2b6d9b36e22880d64b59fa74ab6652da65f24a763b6695698edbaf",
		},
		"google@1.2.0/1.2.0": {
			"bec683ebb55bc16a40511ab50cd59118414aa06744546ab52cc228d900566cd8",
			"deb68290adbda09cf98314260df661439e35d8bd912ec42cd475dab714d00179",
		},
		"v1.md": {
			"e4a3ba198cc995be57407077945a225b32101351556ac816b4dd45aaaa130ecd",
			"78dc783173b86ad6594ab049d56c6414bef1e9e02de787f45cf40d231fd1e72a",
		},
		"v1.d.ts": {
			"4842cf0259315ee5c2073e3d1d1e6450f9408ff46d343d117bddf40a583aa0af",
			"be241caee7ca365724d78e4eb4924eb0669c32747561545362a18cef90a3ca45",
		},
		"v1.schema.json": {
			"4977fff0df6dfd890d51b1dc6f6e9728bef9f24dca58cdd7d1696cffe18f0a84",
			"56c11235ee261d48f68639b3d0d2951c697e2820144d155d9d56b613bb31e80d",
		},
	}
	pair, ok := pairs[name]
	return ok && pair[0] == fmt.Sprintf("%x", sha256.Sum256(host)) && pair[1] == fmt.Sprintf("%x", sha256.Sum256(market))
}
