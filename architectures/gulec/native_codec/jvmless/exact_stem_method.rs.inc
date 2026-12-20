    /// Generate only from exact surface stem transitions, then retain complete tag chain.
    pub fn gulec_generate_exact_stem(&self, stem: &str, tags: &[&str]) -> Result<Vec<NativeAnalysis>, BinaryError> {
        let Some(surface_id) = self.strings.find(stem)? else { return Ok(Vec::new()); };
        for tag in tags {
            if self.morpheme_index_by_id(tag)?.is_none() { return Ok(Vec::new()); }
        }
        let range = self.stem_range(surface_id)?;
        let mut groups = std::collections::BTreeMap::<u32, Vec<usize>>::new();
        for index in range {
            let s = self.stem_at(index)?;
            groups.entry(s.dictionary_index).or_default().push(index);
        }
        let mut out = Vec::new();
        for (dictionary, indices) in groups {
            if self.dictionary(dictionary)?.attributes & (1 << 19) != 0 { continue; }
            let found = self.generate_with_candidate_stems(dictionary, tags, AnalysisLimits::default(), &indices)?;
            out.extend(found.into_iter().filter(|a| a.stem == stem && a.morphemes.iter().skip(1).map(|m| m.id.as_str()).eq(tags.iter().copied())));
        }
        Ok(out)
    }
    /// True for known non-runtime dictionary items.
    pub fn gulec_regular(&self, a: &NativeAnalysis) -> Result<bool, BinaryError> {
        if a.primary_pos == "Unk" { return Ok(false); }
        let Some(index) = self.dictionary_index_by_id(&a.dictionary_id)? else { return Ok(false); };
        Ok(self.dictionary(index)?.attributes & (1 << 19) == 0)
    }

