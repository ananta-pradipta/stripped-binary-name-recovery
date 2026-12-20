# HyDRA error taxonomy: random sample for review

Rule-based categories (first match wins). Columns: package, setting (NCT = related-software transfer, FT = far transfer), name category, ground truth, routed prediction, other head's prediction, selected head, F1, truth sub-tokens found in input.

## router (2,197 errors, 0.9%)

| pkg | setting | category | truth | prediction | other head | head | F1 | evidence |
|---|---|---|---|---|---|---|---|---|
| gdbm | FT | seen | `yy_create_buffer` | `skel__create_buffer` | `yy_create_buffer` | R | 0.67 | 2/2 |
| diffutils2 | NCT | seen | `buffer_lcm` | `safe_muldiv_uint64` | `buffer_lcm` | G | 0.00 | 0/2 |
| nginx118 | NCT | seen | `ngx_http_ssi_get_variable.isra.0` | `ngx_http_ssi_variable` | `ngx_http_ssi_get_variable.isra.0` | G | 0.73 | 5/6 |
| bsdtar | NCT | seen | `write_null` | `wb_consume` | `write_null` | G | 0.00 | 0/2 |
| cvs | FT | seen | `concat` | `concat2` | `concat` | G | 0.00 | 0/1 |
| which2 | NCT | seen | `sh_get_home_dir` | `get_current_user_info` | `sh_get_home_dir` | G | 0.25 | 2/3 |
| cvs | FT | seen | `check_arrival_expand_ecl` | `check_arrival_expand_ecl_sub` | `check_arrival_expand_ecl` | G | 0.89 | 0/4 |
| libsodium | FT | seen | `blake2b_init0` | `lz4_xxh64_reset` | `blake2b_init0` | G | 0.00 | 0/2 |
| coreutils4 | NCT | seen | `fallback_failure_callback` | `unicode_to_utf16be` | `fallback_failure_callback` | G | 0.00 | 0/3 |
| tar2 | NCT | seen | `rpl_getopt` | `rpl_getopt_internal` | `rpl_getopt` | G | 0.80 | 0/2 |
| fossil | NCT | seen | `fts3GetDeltaVarint3` | `skip_bytes` | `fts3GetDeltaVarint3` | G | 0.00 | 0/4 |
| bsdtar | NCT | seen | `set_str_a_characters_bp` | `set_str_d_characters_bp` | `set_str_a_characters_bp` | G | 0.80 | 1/3 |
| cvs | FT | seen | `time_zone_hhmm` | `to_year` | `time_zone_hhmm` | G | 0.00 | 0/3 |
| openresty | NCT | seen | `ngx_log_insert` | `ngx_rbtree_insert_value` | `ngx_log_insert` | G | 0.57 | 0/3 |
| nginx118 | NCT | seen | `ngx_http_log_pipe` | `ngx_http_variable_request_body_length` | `ngx_http_log_pipe` | G | 0.40 | 0/4 |
| cvs | FT | seen | `print_context_number_range` | `bb_verror_msg` | `print_context_number_range` | G | 0.00 | 2/4 |
| fossil | NCT | seen | `memdbClose` | `memdb_unlock` | `memdbClose` | G | 0.50 | 0/2 |
| cvs | FT | seen | `translate_line_number` | `engine_get_pkey_asn1_meths` | `translate_line_number` | G | 0.00 | 0/3 |
| nginx118 | NCT | seen | `ngx_http_limit_conn_merge_conf` | `ngx_http_upstream_merge_loc_conf` | `ngx_http_limit_conn_merge_conf` | G | 0.67 | 0/6 |
| coreutils4 | NCT | seen | `sha1_process_bytes` | `sha1_process_block` | `sha1_process_bytes` | R | 0.67 | 1/3 |

## near (28,564 errors, 12.0%)

| pkg | setting | category | truth | prediction | other head | head | F1 | evidence |
|---|---|---|---|---|---|---|---|---|
| patch2 | NCT | novel-known | `get_tz` | `set_tz` | `sh_mktmpdir` | G | 0.50 | 1/1 |
| gettext | FT | novel-known | `message_print_comment` | `print_c_comment` | `info_menu_sequence` | G | 0.67 | 2/3 |
| bdb | FT | novel-known | `__db_get_assoc_flags` | `sqlite3_db_get_assoc_flags` | `archive_read_disk_can_descend` | G | 0.89 | 3/3 |
| bdb | FT | novel-OOV | `__repmgr_send_request_inval` | `send_request` | `sqlite3_close_v2` | G | 0.67 | 4/4 |
| libsodium | FT | novel-known | `argon2_fill_first_blocks` | `fill_first_blocks` | `xfer_mode_list` | R | 0.86 | 0/4 |
| libsodium | FT | novel-OOV | `ge25519_p1p1_to_p2` | `ge_p1p1_to_p2` | `ge_p1p1_to_p2` | G | 0.75 | 0/2 |
| icu | FT | novel-OOV | `WholeStringBreakIterator_~WholeStringBreakIterator` | `string_iterator_~string_iterator` | `onig_node_~onig_node` | R | 0.50 | 0/8 |
| bdb | FT | novel-known | `__lock_stat_pp` | `db_env_lock_stat` | `archive_read_disk_descend` | G | 0.57 | 2/2 |
| icu | FT | novel-known | `Bignum_Compare` | `compare_ranges` | `pstm_cmp` | G | 0.50 | 0/2 |
| icu | FT | novel-known | `UVector_sortedInsert` | `vector_insert` | `gl_array_remove` | G | 0.67 | 0/3 |
| bdb | FT | novel-OOV | `__ram_set_flags` | `sqlite3_btree_set_flags` | `fts5IndexDataVersion` | G | 0.57 | 3/3 |
| bdb | FT | novel-OOV | `__repmgr_set_keepalive` | `set_keepalive` | `tcpnodelay` | G | 0.80 | 3/3 |
| bdb | FT | novel-OOV | `__ham_set_h_hash` | `sqlite3_vdbe_set_h_hash` | `archive_read_disk_can_descend` | G | 0.67 | 2/3 |
| bdb | FT | novel-OOV | `__bam_set_bt_prefix` | `set_bt_prefix` | `xmlSchemaSAXHandleText` | G | 0.86 | 2/3 |
| fossil | NCT | novel-known | `undo_save_stash` | `create_undo_stash_table` | `renameFixQuotes` | G | 0.57 | 2/3 |
| tengine | NCT | novel-known | `ngx_http_variable_host_comment` | `ngx_http_variable_request_time` | `ngx_http_ssi_date_gmt_local_variable` | G | 0.60 | 2/5 |
| bdb | FT | novel-known | `__blob_file_read` | `file_read` | `ossl_quic_write` | G | 0.80 | 3/3 |
| bdb | FT | novel-known | `__env_set_alloc` | `db_env_set_alloc` | `archive_write_set_skip_file` | G | 0.86 | 3/3 |
| bdb | FT | novel-OOV | `__memp_get_mp_mmapsize` | `db_env_get_mp_max_mmapsize` | `EVP_DigestSignFinal` | G | 0.60 | 2/3 |
| bdb | FT | novel-known | `__mutex_set_init` | `db_env_set_mutex_init` | `archive_read_set_open_callback` | G | 0.75 | 3/3 |

## partial (44,808 errors, 18.8%)

| pkg | setting | category | truth | prediction | other head | head | F1 | evidence |
|---|---|---|---|---|---|---|---|---|
| mbedtls | FT | novel-OOV | `mbedtls_des_setkey` | `DES_set_key_unchecked` | `des_set_key` | R | 0.29 | 1/3 |
| bdb | FT | novel-known | `__db_pthread_mutex_init` | `init_node` | `lutimens` | G | 0.33 | 3/3 |
| mbedtls | FT | novel-OOV | `mbedtls_asn1_free_named_data` | `tbitset_free` | `__archive_write_program_free` | G | 0.29 | 1/5 |
| gettext | FT | novel-known | `set_format_flags_from_context` | `check_format_strings` | `reset_signal_handlers` | G | 0.25 | 3/5 |
| mbedtls | FT | novel-OOV | `mbedtls_mpi_init` | `x509_param_init` | `pstm_init_for_read_unsigned_bin` | G | 0.33 | 1/3 |
| tinycc | FT | novel-OOV | `tccelf_bounds_new` | `x509_set_default_bounds` | `init_cmds` | G | 0.29 | 1/3 |
| bdb | FT | novel-OOV | `__repmgr_msg_thread` | `sqlite3_thread_start` | `findBtree` | G | 0.33 | 2/3 |
| bdb | FT | novel-known | `__db_makeKey` | `aes_init_key` | `MD4_Final` | G | 0.33 | 1/2 |
| mbedtls | FT | novel-OOV | `mbedtls_rsa_pkcs1_decrypt` | `pkcs7_decrypt` | `i2d_PKCS8PrivateKey_fp` | G | 0.33 | 1/4 |
| mbedtls | FT | novel-OOV | `mbedtls_cipher_reset` | `lz4_reset_stream` | `xmlTextReaderQuoteChar` | G | 0.33 | 0/3 |
| mutt | FT | novel-known | `print_indent` | `print_filename_and_frills` | `print_comment` | G | 0.33 | 0/2 |
| bdb | FT | novel-OOV | `__repmgr_refresh_selector` | `sqlite3_repmgr_start` | `tls_retry_write_records` | G | 0.33 | 1/3 |
| icu | FT | novel-known | `T_FileStream_error` | `close_stream` | `gawk_ferror` | G | 0.33 | 2/3 |
| bdb | FT | novel-known | `__env_get_alloc` | `xml_schema_get_valid_errors` | `EC_KEY_METHOD_get_sign` | G | 0.25 | 2/3 |
| mbedtls | FT | novel-OOV | `mbedtls_sha3_kat_test` | `sha3_compare` | `onig_builtin_monitor` | G | 0.33 | 2/4 |
| bdb | FT | novel-OOV | `__fop_write_file` | `bdb0238_write_blob` | `process_archive.constprop.0` | G | 0.33 | 1/3 |
| mbedtls | FT | novel-OOV | `mbedtls_ssl_session_reset_int` | `ssl_handshake_finish` | `tar_stat_destroy` | G | 0.25 | 4/5 |
| bdb | FT | novel-OOV | `__lv_on_ham_log` | `sqlite3_check_log_type` | `pagerOpenWalIfPresent` | G | 0.25 | 1/2 |
| mbedtls | FT | novel-OOV | `mbedtls_psa_get_random` | `bfd_elf_get_symbol_info` | `DES_set_key_checked` | G | 0.22 | 0/4 |
| bdb | FT | novel-OOV | `__repmgr_send_many` | `send_eject_message` | `initial_certreq` | G | 0.33 | 1/3 |

## generic (2,628 errors, 1.1%)

| pkg | setting | category | truth | prediction | other head | head | F1 | evidence |
|---|---|---|---|---|---|---|---|---|
| icu | FT | novel-known | `ResKeyPath_ResKeyPath` | `list_list` | `list_init` | G | 0.00 | 4/6 |
| lmdb | FT | novel-OOV | `mdb_env_close0` | `close_process` | `ngx_resolve_name_done` | G | 0.00 | 0/3 |
| fossil | NCT | novel-known | `cmd_test_http` | `init` | `mdev_main` | G | 0.00 | 2/3 |
| bdb | FT | novel-OOV | `__hamc_chgpg_func` | `do_add` | `_bfd_elf_symbol_refs_local_p` | G | 0.00 | 0/3 |
| gettext | FT | novel-known | `cr_parser_parse_declaration_core` | `do_delete` | `ossl_x509_store_ctx_get_by_subject` | G | 0.00 | 0/4 |
| mutt | FT | novel-known | `include_forward` | `main` | `main` | G | 0.00 | 0/2 |
| gettext | FT | novel-known | `string_desc_fwrite` | `write_buf` | `send_fp_chars` | G | 0.00 | 1/3 |
| bdb | FT | novel-OOV | `__db_pg_sort_44_recover` | `check_copy` | `sqlite3FindInIndex` | G | 0.00 | 1/2 |
| bdb | FT | novel-known | `__clock_expired` | `compare` | `queue_check_insert` | G | 0.00 | 1/2 |
| bdb | FT | novel-OOV | `__bam_compress_marshal_data` | `get_hash` | `xmlCharEncFirstLine` | G | 0.00 | 0/4 |
| bdb | FT | novel-OOV | `__heap_pg_alloc_recover` | `check_copy` | `checkTreePage` | G | 0.00 | 0/3 |
| bdb | FT | novel-OOV | `__bam_repl_recover` | `check_copy` | `tls1_check_chain` | G | 0.00 | 0/3 |
| bdb | FT | novel-OOV | `__ham_groupalloc_recover` | `check_copy` | `bfd_elf64_core_file_p` | G | 0.00 | 0/3 |
| mksh | FT | novel-known | `j_exit` | `cleanup` | `title` | G | 0.00 | 1/1 |
| bdb | FT | novel-known | `__db_truncate_overflow` | `check_copy` | `whereLoopAddVirtual` | G | 0.00 | 1/2 |
| libsodium | FT | novel-OOV | `sodium_pad` | `compare` | `long_i2c` | G | 0.00 | 0/2 |
| icu | FT | novel-OOV | `RegexPattern_patternText(UErrorCode&) const` | `get_next` | `contextMalloc` | G | 0.00 | 0/6 |
| bdb | FT | novel-OOV | `__bam_irep_recover` | `check_copy` | `ossl_quic_write` | G | 0.00 | 0/3 |
| gettext | FT | novel-known | `po_callback_message` | `str_error` | `gl_list_nx_create` | G | 0.00 | 0/2 |
| bdb | FT | novel-OOV | `__heap_pg_alloc_recover` | `check_copy` | `ossl_quic_write` | G | 0.00 | 0/3 |

## no_evidence (105,280 errors, 44.1%)

| pkg | setting | category | truth | prediction | other head | head | F1 | evidence |
|---|---|---|---|---|---|---|---|---|
| libsodium | FT | novel-OOV | `fe25519_invert` | `bn_sqr8x_internal` | `bn_sqr_comba8` | R | 0.00 | 0/2 |
| bdb | FT | novel-OOV | `__memp_get_flags` | `sqlite3_fts5_index_column_type` | `xmlTextReaderGetParserProp` | G | 0.00 | 0/3 |
| bdb | FT | novel-OOV | `finish_gmdb_update` | `recover_vfs_write` | `tls_psk_do_binder` | G | 0.00 | 0/3 |
| icu | FT | novel-known | `PossibleWord_markedCPLength` | `jq_yyget_lineno` | `yy_top_state` | G | 0.00 | 0/4 |
| icu | FT | novel-OOV | `CodePointsVectorizer_~CodePointsVectorizer` | `string_iterator_~string_iterator` | `onig_node_~onig_node` | R | 0.00 | 0/6 |
| bdb | FT | novel-known | `__log_region_detach` | `ossl_dsa_free` | `xmlRelaxNGValidateFullElement` | G | 0.00 | 0/3 |
| mutt | FT | novel-OOV | `mutt_get_name` | `safe_directory_contents` | `safe_directory_contents` | G | 0.00 | 0/3 |
| icu | FT | novel-OOV | `UCharCharacterIterator_first32PostInc` | `pcre2_get_next_code_8` | `lzh_read_pt_bitlen` | G | 0.00 | 0/6 |
| bdb | FT | novel-OOV | `__fop_write_60_recover` | `fts3_eval_phrase_next` | `pkey_rsa_encrypt` | G | 0.00 | 0/3 |
| icu | FT | novel-OOV | `udata_write32` | `xml_list_sort` | `xmlXPathRoot` | G | 0.00 | 0/2 |
| icu | FT | novel-OOV | `MemoryPool_~MemoryPool` | `onig_regset_free` | `set_attr_list` | R | 0.00 | 0/4 |
| bdb | FT | novel-OOV | `__db_pg_free_verify` | `fts3_eval_phrase_merge` | `sqlite3Fts5StorageConfigValue` | G | 0.00 | 0/2 |
| mbedtls | FT | novel-known | `x509_profile_check_key` | `sqlite3_fts5_expr_phrase_size` | `jsonFuncArgMightBeBinary` | G | 0.00 | 0/4 |
| bdb | FT | novel-OOV | `__db_util_sigresend` | `sqlite3_fatal` | `print_descr` | G | 0.00 | 0/2 |
| procps | FT | novel-known | `PreloadSystem` | `diffdir` | `do_sysctl` | R | 0.00 | 0/2 |
| icu | FT | novel-OOV | `LocaleBuilder_~LocaleBuilder` | `adapter_list_~adapter_list` | `trie_delete_trie_node(trie_node*) [clone .part.0]` | G | 0.00 | 0/4 |
| jansson | FT | novel-known | `json_object_iter_set_new` | `xml_x_path_node_trailing` | `xmlXPathLeading` | G | 0.00 | 0/5 |
| tcsh | FT | novel-OOV | `pnote` | `dump_dirs` | `rescan_crontab_dir` | G | 0.00 | 0/1 |
| gettext | FT | novel-known | `cr_font_size_set_absolute_font_size` | `cplus_demangle_fill_operator` | `X509_OBJECT_set1_X509_CRL` | G | 0.00 | 0/6 |
| icu | FT | novel-known | `BreakCache_~BreakCache` | `int_env_reg_int_env_reg` | `string_iterator_~string_iterator` | G | 0.00 | 0/4 |

## missed_evidence (55,066 errors, 23.1%)

| pkg | setting | category | truth | prediction | other head | head | F1 | evidence |
|---|---|---|---|---|---|---|---|---|
| lmdb | FT | novel-OOV | `mdb_midl_append_range` | `move_to_rightmost` | `pstm_lshd.isra.0` | G | 0.00 | 1/4 |
| bdb | FT | novel-known | `__rep_resend_req` | `client_start` | `check_extensions` | G | 0.00 | 1/3 |
| icu | FT | novel-OOV | `u_getIntPropertyValue_74` | `adapter_move_is_ok` | `decode_ptrace_entering` | G | 0.00 | 1/4 |
| expat | FT | novel-known | `metaStartElement` | `xml_print_starttag2` | `display_demangler_styles` | G | 0.00 | 2/3 |
| icu | FT | novel-OOV | `FormattedStringBuilder_getCharPtr() const` | `bfd_getb_signed_64` | `increment_pointer` | G | 0.00 | 1/6 |
| mutt | FT | novel-OOV | `mutt_any_key_to_continue` | `rx_main` | `press_continue` | R | 0.00 | 4/4 |
| bdb | FT | novel-OOV | `__rep_logreq_marshal` | `fileinfo_next` | `BIO_ADDR_make` | G | 0.00 | 1/3 |
| bdb | FT | novel-OOV | `__dbc_idup` | `sqlite3dbc_put` | `viewGetColumnNames` | G | 0.00 | 2/2 |
| tinycc | FT | novel-OOV | `tcc_run_free` | `argument_macro_input_~argument_macro_input` | `free_buffers` | R | 0.00 | 1/3 |
| bdb | FT | novel-OOV | `__bamc_count` | `check_dirty_list` | `_bfd_elf_eh_frame_section_offset` | G | 0.00 | 1/2 |
| bdb | FT | novel-known | `__env_rep_enter` | `fts3_rollback_method` | `archive_read_disk_descend` | G | 0.00 | 2/3 |
| bdb | FT | novel-OOV | `__bam_ca_delete` | `sqlite3_fts5_cursor_add` | `fts3TruncateNode` | G | 0.00 | 1/2 |
| lsof | FT | novel-known | `get_pack` | `read_pointers` | `display_fonts` | G | 0.00 | 2/2 |
| libsodium | FT | novel-known | `_mprotect_readwrite` | `protect` | `yyrealloc` | G | 0.00 | 1/2 |
| bdb | FT | novel-known | `__rep_notify_threads` | `fts5_api_call` | `xmlSchemaXPathEvaluate` | G | 0.00 | 1/3 |
| bdb | FT | novel-known | `__db_rec_repl` | `bdb0105_record_length_error` | `error_not_enough_fields` | G | 0.00 | 2/2 |
| mbedtls | FT | novel-OOV | `mbedtls_rsa_decrypt_decompose_ret` | `to_bits` | `ydhms_diff` | G | 0.00 | 1/5 |
| mbedtls | FT | novel-OOV | `mbedtls_mpi_mod_int` | `dec_get_abs_value` | `decGetInt` | G | 0.00 | 2/4 |
| bdb | FT | novel-known | `__rep_log` | `fts5_sync_method` | `quic_write_again` | G | 0.00 | 2/2 |
| icu | FT | novel-OOV | `Calendar_Calendar` | `date_time_time_func` | `udhcp_init_header` | G | 0.00 | 2/2 |

