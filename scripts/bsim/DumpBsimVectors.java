// Headless: dump the BSim LSH vector of every function in currentProgram.
// args: <h2db path (.mv.db)> <out tsv> <elf_base_hex>
// Output rows: ghidra_entry_minus_delta_hex \t ghidra_name \t self_significance \t hash:tfidx:idfidx,...  (coeff = idfweight[idf]*tfweight[tf], lshweights_nosize.xml)
// First line '#CHECK' rows report BSim's own similarity for a few function pairs so the offline cosine can be verified.
import java.io.*;
import java.util.*;
import generic.lsh.vector.*;
import ghidra.app.script.GhidraScript;
import ghidra.features.bsim.query.*;
import ghidra.features.bsim.query.BSimServerInfo.DBType;
import ghidra.features.bsim.query.description.*;
import ghidra.program.model.listing.*;

public class DumpBsimVectors extends GhidraScript {
	@Override
	protected void run() throws Exception {
		String[] a = getScriptArgs();
		BSimServerInfo info = new BSimServerInfo(DBType.file, null, 0, a[0]);
		long delta = currentProgram.getImageBase().getOffset() - Long.decode(a[2]);
		try (FunctionDatabase db = BSimClientFactory.buildClient(info, true)) {
			if (!db.initialize()) throw new IOException("db init failed: " + db.getLastError());
			LSHVectorFactory vf = db.getLSHVectorFactory();
			GenSignatures gs = new GenSignatures(false);
			gs.setVectorFactory(vf);
			gs.openProgram(currentProgram, null, null, null, null, null);
			FunctionManager fm = currentProgram.getFunctionManager();
			gs.scanFunctions(fm.getFunctions(true), fm.getFunctionCount(), monitor);
			DescriptionManager dm = gs.getDescriptionManager();
			List<FunctionDescription> fds = new ArrayList<>();
			dm.listAllFunctions().forEachRemaining(fds::add);
			VectorCompare vc = new VectorCompare();
			int n = 0;
			try (PrintWriter w = new PrintWriter(new BufferedWriter(new FileWriter(a[1])))) {
				for (int i = 0; i + 1 < fds.size() && i < 40; i += 2) {
					SignatureRecord s1 = fds.get(i).getSignatureRecord(), s2 = fds.get(i + 1).getSignatureRecord();
					if (s1 == null || s2 == null) continue;
					double sim = s1.getLSHVector().compare(s2.getLSHVector(), vc);
					w.printf("#CHECK\t0x%x\t0x%x\t%.6f%n", fds.get(i).getAddress() - delta, fds.get(i + 1).getAddress() - delta, sim);
				}
				for (FunctionDescription fd : fds) {
					SignatureRecord sr = fd.getSignatureRecord();
					if (sr == null) continue;
					LSHVector v = sr.getLSHVector();
					StringBuilder sb = new StringBuilder();
					for (HashEntry e : v.getEntries()) {
						if (sb.length() > 0) sb.append(',');
						sb.append(Integer.toHexString(e.getHash())).append(":").append(e.getTF()).append(":").append(e.getIDF()).append(":").append(String.format("%.6f", e.getCoeff()));
					}
					w.printf("0x%x\t%s\t%.4f\t%s%n", fd.getAddress() - delta, fd.getFunctionName(), vf.getSelfSignificance(v), sb);
					n++;
				}
			}
			gs.dispose();
			println("BSIM_DUMP_DONE " + n + " functions");
		}
	}
}
